//! A serial port pair for the tests of the link's users (specs/0144): the service holds one end
//! as its board link, and the test plays the board on the other or closes it.

use serialport::SerialPort;

/// The two ends of a pseudo-terminal: the board's end first, the service's second.
pub type PortPair = (Box<dyn SerialPort>, Box<dyn SerialPort>);

pub fn port_pair() -> Result<PortPair, serialport::Error> {
    let (board_end, service_end) = serialport::TTYPort::pair()?;
    Ok((Box::new(board_end), Box::new(service_end)))
}
