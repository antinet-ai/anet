//! A connected shopping list that answers may prepare changes to, and what its person does with
//! them (specs/0177).

use super::Connection;
use super::connected_site::{CONTEXT, Lab, chat};
use super::scripted_engine::Written;
use serde_json::{Value, json};

pub const LIST: &str = "eggs\nmilk\nbread\n";
pub const NEW_LIST: &str = "eggs\noat milk\nbread\n";
pub const REQUEST: &str = "Put oat milk on my shopping list instead of milk.";
pub const CHAT: &str = "/v1/chat/completions";
pub const WAITS: &str =
    "[A change to \"notes\" is waiting for your yes. See it and decide with: anet changes]";
pub const NOTHING: &str = "[Nothing was changed in \"notes\".]";

pub async fn with_list() -> Lab {
    let lab = Lab::new(Some(true), CONTEXT).await;
    lab.write("shopping.txt", LIST);
    lab.connect_to_change(&["operator"]).await;
    lab
}

pub fn edit(old_text: &str, new_text: &str) -> Written {
    let arguments = json!({ "file": "shopping.txt", "old_text": old_text, "new_text": new_text });
    Written::Call("notes_edit", arguments)
}

pub fn read_list() -> Written {
    Written::Call("notes_read", json!({ "file": "shopping.txt" }))
}

pub fn one_edit() -> Vec<Vec<Written>> {
    vec![
        vec![read_list()],
        vec![edit("milk", "oat milk")],
        vec![Written::Text("I prepared it.")],
    ]
}

pub async fn ask(lab: &Lab, person: &mut Connection, rounds: Vec<Vec<Written>>) -> Value {
    lab.engine.answer_with(rounds);
    let (status, answer) = person.request("POST", CHAT, Some(chat(REQUEST))).await;
    assert_eq!(status, 200, "{answer}");
    answer
}

pub fn text_of(answer: &Value) -> &str {
    answer["choices"][0]["message"]["content"].as_str().unwrap()
}

pub async fn listed(person: &mut Connection) -> Vec<Value> {
    let (status, listed) = person.request("GET", "/v1/changes", None).await;
    assert_eq!(status, 200, "{listed}");
    listed["data"].as_array().unwrap().clone()
}

pub async fn states(person: &mut Connection) -> Vec<String> {
    listed(person)
        .await
        .iter()
        .map(|change| change["state"].as_str().unwrap().to_string())
        .collect()
}

/// Reads the change as it is shown and answers it.
pub async fn decide(person: &mut Connection, shown_at: &str, decision: &str) -> (u16, Value) {
    let (status, shown) = person.request("GET", shown_at, None).await;
    assert_eq!(status, 200, "{shown}");
    let digest = json!({ "digest": shown["digest"] });
    person.request("POST", decision, Some(digest)).await
}

pub async fn say_yes(person: &mut Connection, number: u64) -> (u16, Value) {
    let shown_at = format!("/v1/changes/{number}");
    decide(person, &shown_at, &format!("{shown_at}/approve")).await
}
