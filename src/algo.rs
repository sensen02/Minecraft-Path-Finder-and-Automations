#![allow(dead_code, non_upper_case_globals, non_snake_case)]

pub mod chat;
pub mod utils;
pub mod pathfinding;
pub mod movement;
pub mod laplace;

// Re-export symbols that main.rs relies on
pub use utils::{BOT, bot};
pub use chat::handle_chat;
pub use movement::tick;
