//! Answers read from the site's connections (specs/0170, CNX-2): the model is offered their
//! tools, the engine runs the calls it makes, and the answer goes on until it needs no more.

mod earlier_rounds;
mod evidence;
mod fitting;
mod offer;
mod rounds;

pub use earlier_rounds::{EarlierRounds, RoundFailure};
pub use evidence::Evidence;
pub use rounds::{ConnectedAnswer, ConnectedRequest, WrittenRound};
