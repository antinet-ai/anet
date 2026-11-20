//! `anet vision listeners`: reads or changes the listeners the vision worker
//! may open (specs/0044, GBR-1). Each change keeps the other listener as it is.

use crate::{CliError, Options, connect};

pub(crate) enum ListenersChange<'a> {
    None,
    Gb28181 { sip: &'a str, media: &'a str },
    Gb28181Off,
    Responder(&'a str),
    ResponderOff,
}

impl<'a> ListenersChange<'a> {
    pub(crate) fn parse(words: &[&'a str]) -> Option<Self> {
        match words {
            [] => Some(Self::None),
            ["gb28181", "off"] => Some(Self::Gb28181Off),
            ["gb28181", sip, media] => Some(Self::Gb28181 { sip, media }),
            ["responder", "off"] => Some(Self::ResponderOff),
            ["responder", interface] => Some(Self::Responder(interface)),
            _ => None,
        }
    }

    fn apply(&self, current: &serde_json::Value) -> Option<serde_json::Value> {
        let (gb28181, responder) = match self {
            Self::None => return None,
            Self::Gb28181 { sip, media } => (
                serde_json::json!({"sip_address": sip, "media_address": media}),
                current["responder_interface"].clone(),
            ),
            Self::Gb28181Off => (
                serde_json::Value::Null,
                current["responder_interface"].clone(),
            ),
            Self::Responder(interface) => {
                (current["gb28181"].clone(), serde_json::json!(interface))
            }
            Self::ResponderOff => (current["gb28181"].clone(), serde_json::Value::Null),
        };
        Some(serde_json::json!({"gb28181": gb28181, "responder_interface": responder}))
    }
}

pub(crate) async fn vision_listeners(
    options: &Options,
    change: ListenersChange<'_>,
) -> Result<(), CliError> {
    let mut client = connect(options).await?;
    let mut current = client
        .request_json("GET", "/v1/vision/listeners", None)
        .await?;
    if let Some(wanted) = change.apply(&current) {
        current = client
            .request_json("PUT", "/v1/vision/listeners", Some(&wanted))
            .await?;
    }
    match current["gb28181"].as_object() {
        Some(listeners) => println!(
            "gb28181: SIP on {}, media on {}",
            listeners["sip_address"].as_str().unwrap_or("?"),
            listeners["media_address"].as_str().unwrap_or("?")
        ),
        None => println!("gb28181: off"),
    }
    println!(
        "discovery responder: {}",
        current["responder_interface"].as_str().unwrap_or("off")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::ListenersChange;

    #[test]
    fn each_change_keeps_the_other_listener() {
        let current = serde_json::json!({
            "gb28181": {"sip_address": "10.0.0.2:5060", "media_address": "10.0.0.2:9000"},
            "responder_interface": "eth0",
        });
        let responder_off = ListenersChange::parse(&["responder", "off"])
            .unwrap()
            .apply(&current)
            .unwrap();
        assert_eq!(responder_off["gb28181"], current["gb28181"]);
        assert!(responder_off["responder_interface"].is_null());
        let moved = ListenersChange::parse(&["gb28181", "10.0.0.3:5060", "10.0.0.3:9000"])
            .unwrap()
            .apply(&current)
            .unwrap();
        assert_eq!(moved["gb28181"]["sip_address"], "10.0.0.3:5060");
        assert_eq!(moved["responder_interface"], "eth0");
        let off = ListenersChange::parse(&["gb28181", "off"])
            .unwrap()
            .apply(&current)
            .unwrap();
        assert!(off["gb28181"].is_null());
        assert!(
            ListenersChange::parse(&[])
                .unwrap()
                .apply(&current)
                .is_none()
        );
        assert!(ListenersChange::parse(&["gb28181", "10.0.0.3:5060"]).is_none());
        assert!(ListenersChange::parse(&["telnet"]).is_none());
    }
}
