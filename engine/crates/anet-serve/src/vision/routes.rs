use super::protocol::{MediaDirectory, WireMethod};
use super::route_table::ROUTES;
use anet_trust::Action;

pub(crate) const CHUNK_UPLOAD_ROUTE: &str = "management/uploadchunk";

const CORE_PREFIX: &str = "visionhost/";
const CORE_ROUTER_PREFIX: &str = "/v1/vision/";
const ROUTER_PREFIX: &str = "/gtw/vision/";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VisionRoute {
    pub public_name: &'static str,
    pub action: Action,
}

impl VisionRoute {
    pub fn router_path(&self) -> String {
        if self.public_name.starts_with(CORE_PREFIX) {
            format!("{CORE_ROUTER_PREFIX}{}", self.public_name)
        } else {
            format!("{ROUTER_PREFIX}{}", self.public_name)
        }
    }

    pub fn method(&self) -> WireMethod {
        if self.public_name == CHUNK_UPLOAD_ROUTE {
            WireMethod::Put
        } else {
            WireMethod::Post
        }
    }
}

pub(crate) fn find(name: &str) -> Option<VisionRoute> {
    let wanted = name.to_ascii_lowercase();
    ROUTES
        .iter()
        .find(|(public_name, _)| *public_name == wanted)
        .map(|&(public_name, action)| VisionRoute {
            public_name,
            action,
        })
}

pub(crate) fn media_action(directory: MediaDirectory) -> Action {
    match directory {
        MediaDirectory::Event
        | MediaDirectory::Camera
        | MediaDirectory::Logo
        | MediaDirectory::Audio => Action::ViewVision,
        MediaDirectory::Web => Action::ManageVisionSystem,
        MediaDirectory::Libraries => Action::ManageVisionLibraries,
    }
}

pub(crate) fn media_path(path: &str) -> Option<(MediaDirectory, String)> {
    let mut components = path.split('/');
    let directory = MediaDirectory::from_name(components.next()?)?;
    let below: Vec<&str> = components.collect();
    if below.is_empty() {
        return None;
    }
    for component in &below {
        let acceptable = !component.is_empty()
            && *component != "."
            && *component != ".."
            && component
                .bytes()
                .all(|byte| (0x20..0x7f).contains(&byte) && byte != b'\\');
        if !acceptable {
            return None;
        }
    }
    Some((directory, below.join("/")))
}

pub(crate) fn media_content_type(path: &str) -> &'static str {
    let extension = path
        .rsplit_once('.')
        .map(|(_, extension)| extension.to_ascii_lowercase())
        .unwrap_or_default();
    match extension.as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "bmp" => "image/bmp",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "mp4" => "video/mp4",
        "ogg" => "audio/ogg",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "aac" => "audio/aac",
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::path::PathBuf;

    #[test]
    fn the_route_table_matches_the_router() {
        let listed = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../vision/config/service-channel-routes.txt");
        let text = std::fs::read_to_string(&listed).unwrap();
        let router: HashSet<&str> = text
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .collect();
        let table: HashSet<&str> = ROUTES.iter().map(|(name, _)| *name).collect();
        assert_eq!(table.len(), ROUTES.len(), "the table names a route twice");
        let missing: Vec<_> = router.difference(&table).collect();
        let extra: Vec<_> = table.difference(&router).collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "routes with no action: {missing:?}; actions for routes the router lacks: {extra:?}"
        );
    }

    #[test]
    fn names_map_to_router_paths() {
        let add = find("Camera/Add").unwrap();
        assert_eq!(add.action, Action::ManageCameras);
        assert_eq!(add.router_path(), "/gtw/vision/camera/add");
        let detect = find("visionhost/PTaskDetectPic").unwrap();
        assert_eq!(detect.router_path(), "/v1/vision/visionhost/ptaskdetectpic");
        assert_eq!(detect.method(), WireMethod::Post);
        assert_eq!(find(CHUNK_UPLOAD_ROUTE).unwrap().method(), WireMethod::Put);
        assert!(find("login/DoLogin").is_none());
        assert!(find("camera/add/").is_none());
        assert!(find("").is_none());
    }

    #[test]
    fn sensitive_reads_need_more_than_view() {
        for (name, _) in ROUTES {
            assert_eq!(*name, name.to_ascii_lowercase());
        }
        for library in ["library/queryfaces", "bodylibrary/getpersonpicture"] {
            assert_eq!(find(library).unwrap().action, Action::ManageVisionLibraries);
        }
        for credentialed in ["camera/page", "camera/onvifget"] {
            assert_eq!(find(credentialed).unwrap().action, Action::ManageCameras);
        }
        for internal in [
            "system/querymqttadapterparam",
            "system/queryhttpinterfaceparam",
            "visionhost/querylogs",
            "event/exportalarm",
        ] {
            assert_eq!(find(internal).unwrap().action, Action::ManageVisionSystem);
        }
        assert_eq!(find("event/page").unwrap().action, Action::ViewVision);
    }

    #[test]
    fn media_paths_are_checked_before_the_worker() {
        assert_eq!(
            media_path("event/20261114/a.jpg"),
            Some((MediaDirectory::Event, "20261114/a.jpg".to_string()))
        );
        assert_eq!(
            media_path("weblibPic/facePicture/1.jpg").map(|(directory, _)| directory),
            Some(MediaDirectory::Libraries)
        );
        for refused in [
            "",
            "event",
            "event/",
            "/event/a.jpg",
            "event//a.jpg",
            "event/../db/vision.db",
            "event/./a.jpg",
            "event/a\\b.jpg",
            "event/a\u{7f}.jpg",
            "event/caf\u{e9}.jpg",
            "db/vision.db",
            "conf/auth.json",
            "Event/a.jpg",
        ] {
            assert_eq!(media_path(refused), None, "{refused:?}");
        }
        assert_eq!(
            media_action(MediaDirectory::Libraries),
            Action::ManageVisionLibraries
        );
        assert_eq!(
            media_action(MediaDirectory::Web),
            Action::ManageVisionSystem
        );
        assert_eq!(media_action(MediaDirectory::Event), Action::ViewVision);
        assert_eq!(media_content_type("a/b.JPG"), "image/jpeg");
        assert_eq!(media_content_type("a/b.html"), "application/octet-stream");
        assert_eq!(media_content_type("a/b"), "application/octet-stream");
    }
}
