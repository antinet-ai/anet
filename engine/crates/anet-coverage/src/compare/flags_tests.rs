//! The options of `compare serve-anet` (specs/0128, PSA-9).

use super::*;

fn flags(arguments: &[&str]) -> Flags {
    let arguments: Vec<String> = arguments.iter().map(|text| text.to_string()).collect();
    Flags::parse(&arguments).expect("the options parse")
}

#[test]
fn the_prefix_store_limit_is_optional_and_a_number() {
    let absent = flags(&["--threads", "4"]);
    assert_eq!(
        absent
            .optional_number::<u32>("prefix-store-megabytes")
            .expect("absent is allowed"),
        None
    );

    let none = flags(&["--prefix-store-megabytes", "0"]);
    assert_eq!(
        none.optional_number::<u32>("prefix-store-megabytes")
            .expect("a number"),
        Some(0)
    );

    let wrong = flags(&["--prefix-store-megabytes", "off"]);
    let error = wrong
        .optional_number::<u32>("prefix-store-megabytes")
        .expect_err("not a number");
    assert!(error.to_string().contains("must be a number"), "{error}");
}
