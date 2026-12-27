use super::*;
use anet_lm::mtmd::{MtmdInputChunkType, MtmdInputChunks};

const DIGEST: &str = "9f86d081";

/// A chunk that lies on `n_positions` positions and fills `n_cells` cells,
/// whatever the picture behind it would give.
fn push_medium(prompt: &mut PromptTokens, ordinal: usize, n_positions: u32, n_cells: usize) {
    prompt
        .push_medium(
            format!("{DIGEST}#{ordinal}"),
            image_chunk(),
            n_positions,
            n_cells,
        )
        .expect("the chunk has a place");
}

fn image_chunk() -> MtmdInputChunk<'static> {
    let chunks = MtmdInputChunks::for_tests();
    let image = (0..chunks.len())
        .filter_map(|index| chunks.get(index))
        .find(|chunk| chunk.chunk_type() == MtmdInputChunkType::Image)
        .expect("the runtime's test chunks hold an image");
    image.copy().expect("the chunk is copied")
}

fn text(prompt: &mut PromptTokens, tokens: &[i32]) {
    let tokens: Vec<LmToken> = tokens.iter().copied().map(LmToken::new).collect();
    prompt.push_text(&tokens);
}

fn medium_keys(ordinal: usize, n_positions: u32) -> Vec<PositionKey> {
    (0..n_positions)
        .map(|position_in_chunk| PositionKey::Media {
            name: Arc::from(format!("{DIGEST}#{ordinal}")),
            position_in_chunk,
        })
        .collect()
}

fn tokens_at(prompt: &PromptTokens, index: usize, budget: usize) -> Option<Vec<i32>> {
    match prompt.piece_at(index, budget)? {
        PromptPiece::Tokens(tokens) => Some(tokens),
        PromptPiece::Media(_) => panic!("a medium starts at {index}"),
    }
}

fn medium_starts_at(prompt: &PromptTokens, index: usize) -> bool {
    matches!(prompt.piece_at(index, 1), Some(PromptPiece::Media(_)))
}

/// specs/0183 CCO-6, specs/0144 LCF-12: under M-RoPE a medium fills more
/// cells than it takes positions.
#[test]
fn a_medium_between_texts_is_counted_by_positions_and_by_cells() {
    let mut prompt = PromptTokens::default();
    text(&mut prompt, &[1, 2, 3]);
    push_medium(&mut prompt, 0, 4, 16);
    text(&mut prompt, &[4]);
    text(&mut prompt, &[5]);

    assert_eq!(prompt.n_positions(), 9);
    assert_eq!(prompt.n_cells(), 21);
    assert_eq!(
        prompt.token_ids(),
        [
            Some(1),
            Some(2),
            Some(3),
            None,
            None,
            None,
            None,
            Some(4),
            Some(5)
        ]
    );
    assert_eq!(prompt.text_after_media(), [4, 5].map(LmToken::new));
    let mut expected: Vec<PositionKey> = [1, 2, 3].map(PositionKey::Token).to_vec();
    expected.extend(medium_keys(0, 4));
    expected.extend([4, 5].map(PositionKey::Token));
    assert_eq!(prompt.position_keys(), expected);
}

#[test]
fn a_piece_ends_at_the_next_medium_and_none_starts_inside_one() {
    let mut prompt = PromptTokens::default();
    text(&mut prompt, &[1, 2, 3]);
    push_medium(&mut prompt, 0, 2, 2);
    text(&mut prompt, &[4, 5]);

    assert_eq!(tokens_at(&prompt, 0, 2), Some(vec![1, 2]));
    assert_eq!(tokens_at(&prompt, 1, 64), Some(vec![2, 3]));
    assert!(medium_starts_at(&prompt, 3));
    assert!(prompt.piece_at(4, 64).is_none());
    assert_eq!(tokens_at(&prompt, 5, 64), Some(vec![4, 5]));
    assert!(prompt.piece_at(7, 64).is_none());
    assert!(prompt.piece_at(8, 64).is_none());
}

/// An image given twice, whose second place starts where the first ends,
/// and an image the projector splits: each chunk keeps a name of its own.
#[test]
fn media_beside_each_other_first_and_last_keep_their_places() {
    let mut prompt = PromptTokens::default();
    push_medium(&mut prompt, 0, 2, 4);
    push_medium(&mut prompt, 1, 3, 3);
    assert_eq!(prompt.n_positions(), 5);
    assert_eq!(prompt.n_cells(), 7);
    assert!(prompt.text_after_media().is_empty());
    assert!(medium_starts_at(&prompt, 0));
    assert!(prompt.piece_at(1, 8).is_none());
    assert!(medium_starts_at(&prompt, 2));
    assert_eq!(
        prompt.position_keys(),
        [medium_keys(0, 2), medium_keys(1, 3)].concat()
    );

    text(&mut prompt, &[7]);
    assert_eq!(tokens_at(&prompt, 5, 8), Some(vec![7]));
    push_medium(&mut prompt, 2, 1, 1);
    assert!(prompt.text_after_media().is_empty());
}

/// specs/0183 CCO-14.
#[test]
fn a_chunk_of_no_positions_is_refused_and_leaves_the_prompt_as_it_was() {
    let mut prompt = PromptTokens::default();
    text(&mut prompt, &[1]);
    let refused = prompt.push_medium(DIGEST.to_string(), image_chunk(), 0, 4);
    assert!(matches!(
        refused,
        Err(TokenizationError::MediaChunkWithoutPositions)
    ));
    assert_eq!(prompt.n_positions(), 1);
    assert_eq!(prompt.n_cells(), 1);
    assert_eq!(tokens_at(&prompt, 0, 8), Some(vec![1]));
}

#[test]
fn an_empty_prompt_holds_nothing_to_read() {
    let prompt = PromptTokens::default();
    assert_eq!((prompt.n_positions(), prompt.n_cells()), (0, 0));
    assert!(prompt.piece_at(0, 8).is_none());
    assert!(prompt.text_after_media().is_empty());
}
