//! Answers read from the site's connections (specs/0170, CNX-2): the model is offered their
//! tools, the engine runs the calls it makes, and the answer goes on until it needs no more. The
//! tables of a conversation are queried in the same way (specs/0186).

mod calls;
mod closing_line;
mod earlier_rounds;
mod evidence;
mod fitting;
mod not_offered;
mod offer;
mod rounds;
mod tables;

pub use closing_line::take_out_closing_lines;
pub use earlier_rounds::{EarlierRounds, RoundFailure};
pub use evidence::Evidence;
pub use not_offered::{NotOffered, WhyNotOffered};
pub use rounds::{ConnectedAnswer, ConnectedRequest, Offered, WrittenRound};
pub use tables::texts_with_lines;
