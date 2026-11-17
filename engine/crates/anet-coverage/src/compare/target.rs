//! Where an engine under comparison listens (specs/0064, CMP-2): a local
//! socket or a loopback TCP port, and nothing else.

use super::CompareError;
use std::net::SocketAddr;
use std::path::PathBuf;
use tokio::io::{AsyncRead, AsyncWrite};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    LocalSocket(PathBuf),
    Loopback(SocketAddr),
}

pub trait Connection: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Connection for T {}

impl Target {
    /// `unix:<path>` or `tcp:<loopback address>:<port>`.
    pub fn parse(text: &str) -> Result<Self, CompareError> {
        if let Some(path) = text.strip_prefix("unix:") {
            return Ok(Self::LocalSocket(PathBuf::from(path)));
        }
        let Some(address) = text.strip_prefix("tcp:") else {
            return Err(CompareError::TargetForm(text.to_string()));
        };
        let address: SocketAddr = address
            .parse()
            .map_err(|_| CompareError::TargetForm(text.to_string()))?;
        if !address.ip().is_loopback() {
            return Err(CompareError::NotLoopback(address));
        }
        Ok(Self::Loopback(address))
    }

    pub async fn connect(&self) -> std::io::Result<Box<dyn Connection>> {
        match self {
            Self::LocalSocket(path) => Ok(Box::new(anet_test_support::connect_local(path).await?)),
            Self::Loopback(address) => {
                let stream = tokio::net::TcpStream::connect(address).await?;
                stream.set_nodelay(true)?;
                Ok(Box::new(stream))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_that_is_not_loopback_is_refused_before_any_connection() {
        for address in [
            "tcp:192.168.1.10:8080",
            "tcp:8.8.8.8:443",
            "tcp:[2001:db8::1]:80",
        ] {
            assert!(
                matches!(Target::parse(address), Err(CompareError::NotLoopback(_))),
                "{address}"
            );
        }
    }

    #[test]
    fn loopback_addresses_and_local_sockets_are_taken() {
        assert!(matches!(
            Target::parse("tcp:127.0.0.1:8080"),
            Ok(Target::Loopback(_))
        ));
        assert!(matches!(
            Target::parse("tcp:[::1]:8080"),
            Ok(Target::Loopback(_))
        ));
        assert_eq!(
            Target::parse("unix:/run/anet.sock").expect("a socket path"),
            Target::LocalSocket(PathBuf::from("/run/anet.sock"))
        );
    }

    #[test]
    fn a_name_instead_of_an_address_is_refused() {
        for text in [
            "tcp:localhost:8080",
            "http://127.0.0.1:8080",
            "127.0.0.1:8080",
        ] {
            assert!(
                matches!(Target::parse(text), Err(CompareError::TargetForm(_))),
                "{text}"
            );
        }
    }
}
