//! What a model is told of a connected folder, and what its search begins with (specs/0201,
//! WIC-1, WIC-3, WIC-7), on an engine whose rounds each test writes out. Needs `TEST_MODEL`.

mod common;

use common::connected_site::{CONTEXT, FLAT, Lab, QUESTION, chat};
use common::scripted_engine::Written;
use serde_json::{Value, json};

const ROUTE: &str = "/v1/chat/completions";
const README: &str = "# Notes\n\nWhat the household has agreed on.\n\n## Flat\n\nSee flat.txt.\n";

fn search(query: &str) -> Written {
    Written::Call("notes_search", json!({ "query": query }))
}

/// The descriptions of the tools the model was offered in its first prompt.
fn offered_descriptions(lab: &Lab) -> Vec<String> {
    lab.engine.tool_prompts()[0]
        .tools
        .iter()
        .map(|tool| {
            tool["function"]["description"]
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect()
}

async fn ask(lab: &Lab, rounds: Vec<Vec<Written>>) -> Value {
    lab.engine.answer_with(rounds);
    let (status, answer) = lab
        .operator()
        .await
        .request("POST", ROUTE, Some(chat(QUESTION)))
        .await;
    assert_eq!(status, 200, "{answer}");
    answer
}

/// WIC-1, WIC-3.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_is_told_what_the_folder_holds_and_the_same_from_request_to_request() {
    let lab = Lab::new(Some(true), CONTEXT).await;
    lab.write("flat.txt", FLAT);
    lab.write("README.md", README);
    lab.connect_notes().await;
    ask(&lab, vec![vec![Written::Text("Hello.")]]).await;
    let first = offered_descriptions(&lab);
    assert_eq!(
        first[0],
        "Connection \"notes\": Search the files of the folder \"notes\", which the person who \
         asks has connected. It holds 2 files that can be read, most of them .md and .txt files. \
         At its top are the files README.md and flat.txt. Call it before answering whenever a \
         question is about this folder, what it is for or anything in it, also where a general \
         answer is at hand. Returns the best passages with their file and line numbers. What \
         the files do not say is not known: say so and do not guess."
    );
    assert_eq!(
        first[1],
        "Connection \"notes\": Read a file of the folder \"notes\", whole or from one line to \
         another. A file at its top can be read by its name."
    );

    // The start of a conversation's prompts stays as the engine has read it (CNX-4), though
    // the folder has changed.
    lab.write("trip.txt", "Trains leave at nine.\n");
    ask(&lab, vec![vec![Written::Text("Hello.")]]).await;
    assert_eq!(offered_descriptions(&lab), first);

    // A folder that is connected again is looked at again.
    lab.connect_notes().await;
    ask(&lab, vec![vec![Written::Text("Hello.")]]).await;
    let again = offered_descriptions(&lab);
    assert!(
        again[0].contains("It holds 3 files that can be read"),
        "{}",
        again[0]
    );
    assert!(
        again[0].contains("README.md, flat.txt and trip.txt"),
        "{}",
        again[0]
    );
    lab.running.stop().await;
}

/// WIC-7.
#[tokio::test(flavor = "multi_thread")]
async fn the_first_search_of_an_answer_begins_with_the_file_that_describes_the_folder() {
    let lab = Lab::new(Some(true), CONTEXT).await;
    lab.write("flat.txt", FLAT);
    lab.write("README.md", README);
    lab.connect_notes().await;
    let answer = ask(
        &lab,
        vec![
            vec![search("deposit")],
            vec![search("address")],
            vec![Written::Text("It is 900.")],
        ],
    )
    .await;
    let prompts = lab.engine.tool_prompts();
    let results: Vec<&str> = prompts[2]
        .messages
        .iter()
        .filter(|message| message["role"] == "tool")
        .map(|message| message["content"].as_str().unwrap())
        .collect();
    assert_eq!(
        results[0],
        "README.md, lines 1 to 7:\n# Notes\n\nWhat the household has agreed on.\n\n## Flat\n\n\
         See flat.txt.\n\nflat.txt, lines 1 to 2:\nAddress: 4 Rose Street.\nThe deposit is 900."
    );
    assert_eq!(
        results[1],
        "flat.txt, lines 1 to 2:\nAddress: 4 Rose Street.\nThe deposit is 900."
    );
    let evidence = answer["evidence"].as_array().unwrap();
    assert_eq!(
        evidence[0]["sources"],
        json!([
            { "kind": "file_lines", "file": "README.md", "first_line": 1, "last_line": 7 },
            { "kind": "file_lines", "file": "flat.txt", "first_line": 1, "last_line": 2 }
        ])
    );
    assert_eq!(
        evidence[1]["sources"].as_array().unwrap().len(),
        1,
        "{evidence:?}"
    );

    // The next answer is another one, and its first search begins with the start again.
    let answer = ask(
        &lab,
        vec![vec![search("deposit")], vec![Written::Text("900.")]],
    )
    .await;
    assert_eq!(answer["evidence"][0]["sources"][0]["file"], "README.md");
    lab.running.stop().await;
}
