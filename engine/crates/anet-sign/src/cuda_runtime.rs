//! The CUDA files of a typed-decision runtime bundle (specs/0111, GDR-2): ONNX Runtime's provider
//! libraries from the GPU build's `lib/`, and the NVIDIA libraries the CUDA provider needs, from a
//! folder the build machine fills with the files themselves under their SONAMEs.

use super::{CliError, io_error};
use anet_trust::TypedRuntimeCuda;
use std::fs;
use std::path::{Path, PathBuf};

const PROVIDERS: [&str; 2] = [
    "libonnxruntime_providers_shared.so",
    "libonnxruntime_providers_cuda.so",
];
/// The CUDA provider's NEEDED entries besides the driver, read from the 1.28.0 GPU build
/// (specs/0111 context), in the order the runner loads them.
const CUDA_LIBRARIES: [&str; 4] = [
    "libcudart.so.13",
    "libcublasLt.so.13",
    "libcublas.so.13",
    "libcurand.so.10",
];
/// cuDNN's graph library, which its other libraries need, is loaded first and the front library,
/// which opens the others, last.
const CUDNN_GRAPH: &str = "libcudnn_graph.so.9";
const CUDNN_FRONT: &str = "libcudnn.so.9";
const CUDNN_PREFIX: &str = "libcudnn_";
const CUDNN_SUFFIX: &str = ".so.9";

/// A file to copy into the bundle: where it is read from and the name it is stored under.
pub(super) struct CudaFile {
    pub(super) source: PathBuf,
    pub(super) name: String,
}

/// Takes `--cuda-libraries <dir>` out of the options, so the rest parse as before.
pub(super) fn take_cuda_libraries(
    options: &[String],
) -> Result<(Option<PathBuf>, Vec<String>), CliError> {
    let mut libraries = None;
    let mut rest = Vec::with_capacity(options.len());
    let mut remaining = options.iter();
    while let Some(option) = remaining.next() {
        if option == "--cuda-libraries" {
            let value = remaining
                .next()
                .ok_or_else(|| CliError::Usage("--cuda-libraries needs a value".to_string()))?;
            if libraries.replace(PathBuf::from(value)).is_some() {
                return Err(CliError::Usage(
                    "--cuda-libraries is given twice".to_string(),
                ));
            }
        } else {
            rest.push(option.clone());
        }
    }
    Ok((libraries, rest))
}

fn regular_file(path: PathBuf) -> Result<PathBuf, CliError> {
    let metadata = fs::symlink_metadata(&path).map_err(io_error("inspect", &path))?;
    if !metadata.is_file() {
        return Err(CliError::Usage(format!(
            "{} is not a regular file; the bundle takes the library itself, never a link",
            path.display()
        )));
    }
    Ok(path)
}

/// The cuDNN libraries in `folder`, graph first and the front library last.
fn cudnn_libraries(folder: &Path) -> Result<Vec<String>, CliError> {
    let mut others = Vec::new();
    for item in fs::read_dir(folder).map_err(io_error("read", folder))? {
        let item = item.map_err(io_error("read", folder))?;
        let name = item.file_name().to_string_lossy().into_owned();
        if name.starts_with(CUDNN_PREFIX) && name.ends_with(CUDNN_SUFFIX) && name != CUDNN_GRAPH {
            others.push(name);
        }
    }
    others.sort();
    let mut ordered = vec![CUDNN_GRAPH.to_string()];
    ordered.extend(others);
    ordered.push(CUDNN_FRONT.to_string());
    Ok(ordered)
}

/// The CUDA part of the entry and the files to copy, or the first one missing or not a file.
pub(super) fn cuda_files(
    archive_libraries: &Path,
    nvidia_libraries: &Path,
) -> Result<(TypedRuntimeCuda, Vec<CudaFile>), CliError> {
    let mut files = Vec::new();
    for name in PROVIDERS {
        files.push(CudaFile {
            source: regular_file(archive_libraries.join(name))?,
            name: name.to_string(),
        });
    }
    let mut libraries: Vec<String> = CUDA_LIBRARIES.iter().map(|name| name.to_string()).collect();
    libraries.extend(cudnn_libraries(nvidia_libraries)?);
    for name in &libraries {
        files.push(CudaFile {
            source: regular_file(nvidia_libraries.join(name))?,
            name: name.clone(),
        });
    }
    Ok((
        TypedRuntimeCuda {
            providers: PROVIDERS.iter().map(|name| name.to_string()).collect(),
            libraries,
        },
        files,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder_with(names: &[&str]) -> tempfile::TempDir {
        let folder = anet_test_support::private_temp_dir();
        for name in names {
            fs::write(folder.path().join(name), name.as_bytes()).unwrap();
        }
        folder
    }

    #[test]
    fn the_cuda_files_are_ordered_for_loading() {
        let archive = folder_with(&PROVIDERS);
        let nvidia = folder_with(&[
            "libcudart.so.13",
            "libcublasLt.so.13",
            "libcublas.so.13",
            "libcurand.so.10",
            "libcudnn.so.9",
            "libcudnn_graph.so.9",
            "libcudnn_ops.so.9",
            "libcudnn_engines_precompiled.so.9",
        ]);
        let (cuda, files) = cuda_files(archive.path(), nvidia.path()).unwrap();
        assert_eq!(
            cuda.libraries,
            [
                "libcudart.so.13",
                "libcublasLt.so.13",
                "libcublas.so.13",
                "libcurand.so.10",
                "libcudnn_graph.so.9",
                "libcudnn_engines_precompiled.so.9",
                "libcudnn_ops.so.9",
                "libcudnn.so.9"
            ]
        );
        assert_eq!(files.len(), 10);
    }

    #[test]
    fn a_missing_library_or_a_link_is_refused() {
        let archive = folder_with(&PROVIDERS);
        let nvidia = folder_with(&["libcudart.so.13", "libcublasLt.so.13", "libcublas.so.13"]);
        assert!(cuda_files(archive.path(), nvidia.path()).is_err());
        #[cfg(unix)]
        {
            let linked = folder_with(&[
                "libcudart.so.13.0.96",
                "libcublasLt.so.13",
                "libcublas.so.13",
                "libcurand.so.10",
                "libcudnn.so.9",
                "libcudnn_graph.so.9",
            ]);
            std::os::unix::fs::symlink(
                "libcudart.so.13.0.96",
                linked.path().join("libcudart.so.13"),
            )
            .unwrap();
            let error = cuda_files(archive.path(), linked.path()).err().unwrap();
            assert!(error.to_string().contains("never a link"), "{error}");
        }
    }

    #[test]
    fn the_option_is_taken_once() {
        let options: Vec<String> = ["--key", "k", "--cuda-libraries", "/n", "--version", "1"]
            .iter()
            .map(|option| option.to_string())
            .collect();
        let (libraries, rest) = take_cuda_libraries(&options).unwrap();
        assert_eq!(libraries, Some(PathBuf::from("/n")));
        assert_eq!(rest, ["--key", "k", "--version", "1"]);
        let twice: Vec<String> = ["--cuda-libraries", "/a", "--cuda-libraries", "/b"]
            .iter()
            .map(|option| option.to_string())
            .collect();
        assert!(take_cuda_libraries(&twice).is_err());
    }
}
