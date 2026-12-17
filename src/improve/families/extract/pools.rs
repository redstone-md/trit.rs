//! The pools that `extract` draws names, places, products, topics and
//! companies from, and the words its notes write currencies and months in.
//! ASCII only, so that no normalisation question reaches a verdict.

pub(super) const FIRST_NAMES: [&str; 20] = [
    "Anna", "Marco", "Priya", "Lucas", "Sofia", "Daniel", "Mei", "Omar", "Elena", "Jonas", "Laura", "Tomas", "Aisha", "Victor", "Hannah",
    "Ravi", "Clara", "Pablo", "Nina", "Erik",
];
pub(super) const LAST_NAMES: [&str; 20] = [
    "Petrova",
    "Rossi",
    "Sharma",
    "Novak",
    "Becker",
    "Silva",
    "Tanaka",
    "Haddad",
    "Larsen",
    "Moreau",
    "Kowalski",
    "Fischer",
    "Okafor",
    "Lindqvist",
    "Duarte",
    "Brennan",
    "Costa",
    "Ivanov",
    "Weber",
    "Nakamura",
];
pub(super) const CITIES: [&str; 20] = [
    "Lisbon", "Oslo", "Denver", "Osaka", "Krakow", "Lyon", "Porto", "Austin", "Dublin", "Seville", "Tallinn", "Leeds", "Graz", "Utrecht",
    "Bergen", "Turin", "Malmo", "Quebec", "Perth", "Busan",
];
pub(super) const ITEMS: [&str; 16] = [
    "desk lamp",
    "office chair",
    "monitor stand",
    "standing desk",
    "keyboard tray",
    "filing cabinet",
    "bookshelf",
    "whiteboard",
    "laptop stand",
    "desk fan",
    "footrest",
    "coat rack",
    "paper shredder",
    "label printer",
    "wall clock",
    "document scanner",
];
pub(super) const TOPICS: [&str; 12] = [
    "budget review",
    "product launch",
    "hiring plan",
    "quarterly report",
    "client onboarding",
    "security audit",
    "office move",
    "sales forecast",
    "training schedule",
    "vendor selection",
    "website redesign",
    "team offsite",
];
pub(super) const COMPANIES: [&str; 16] = [
    "Northwind Traders",
    "Atlas Freight",
    "Bluefield Labs",
    "Crescent Foods",
    "Delta Robotics",
    "Evergreen Supply",
    "Granite Works",
    "Harbor Logistics",
    "Ironwood Tools",
    "Juniper Media",
    "Keystone Energy",
    "Lumen Optics",
    "Meridian Health",
    "Oakridge Textiles",
    "Pinnacle Paper",
    "Riverside Bakery",
];
/// Currency codes, and how a note names each and signs its amounts.
pub(super) const CURRENCIES: [&str; 4] = ["EUR", "USD", "GBP", "CHF"];
pub(super) const CURRENCY_NAMES: [&str; 4] = ["euros", "US dollars", "pounds", "Swiss francs"];
pub(super) const CURRENCY_SIGNS: [&str; 4] = ["€", "$", "£", "CHF "];
pub(super) const MONTHS: [&str; 12] =
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
