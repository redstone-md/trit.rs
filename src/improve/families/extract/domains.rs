//! The three kinds of record `extract` writes notes about, and the
//! sentences that give each field.

use super::records::{Domain, FieldDef, Rank, Source};

/// A field with neither a distractor nor an order.
const fn field(key: &'static str, source: Source, about: &'static str, mentions: &'static [&'static str]) -> FieldDef {
    FieldDef { key, source, about, mentions, distractor: None, rank: None, may_be_absent: true }
}

/// A field with a distractor sentence, ranked against the value when
/// the sentence implies an order.
const fn distracted(
    key: &'static str,
    source: Source,
    about: &'static str,
    mentions: &'static [&'static str],
    distractor: &'static str,
    rank: Option<Rank>,
) -> FieldDef {
    FieldDef { key, source, about, mentions, distractor: Some(distractor), rank, may_be_absent: true }
}

/// The domains, in the order a note's domain is drawn from.
pub(super) const DOMAINS: [Domain; 3] = [
    Domain {
        noun: "order",
        tool: "record_order",
        description: "Record a customer order.",
        fields: [
            distracted(
                "customer",
                Source::Person,
                "full name of the customer who placed the order",
                &["{v} placed the order.", "The order was placed by {v}."],
                "{d} from the sales team entered the order for the customer, {v}.",
                None,
            ),
            distracted(
                "order_id",
                Source::Code("ORD-", 5),
                "reference of this order",
                &["The order reference is {v}.", "This order is filed under {v}."],
                "The order {v} replaces the cancelled order {d}.",
                None,
            ),
            distracted(
                "item",
                Source::Item,
                "product ordered",
                &["The product ordered is the {v}.", "The customer wants the {v}.", "The order covers the {v}."],
                "The customer first asked about the {d} but ordered the {v}.",
                None,
            ),
            distracted(
                "quantity",
                Source::Count(1, 500),
                "number of units ordered now",
                &["The order is for {v} units.", "{v} units were ordered."],
                "The customer bought {d} units last time and orders {v} units now.",
                None,
            ),
            distracted(
                "unit_price",
                Source::Money(100, 99_999),
                "price charged per unit, as a number",
                &["Each unit costs {v}.", "The price per unit is {v}."],
                "The list price is {d}, but each unit is charged {v}.",
                Some(Rank::Above),
            ),
            distracted(
                "delivery_date",
                Source::Date,
                "date the delivery is now planned for, as YYYY-MM-DD",
                &["Delivery is planned for {v}.", "The goods should arrive on {v}."],
                "Delivery, first promised for {d}, is now planned for {v}.",
                None,
            ),
            distracted(
                "city",
                Source::City,
                "city the order is delivered to",
                &["The order is delivered to {v}.", "The order goes to a site in {v}.", "The delivery address is in {v}."],
                "The order ships from the warehouse in {d} to {v}.",
                None,
            ),
            field(
                "express",
                Source::Flag,
                "whether express shipping was chosen",
                &[
                    "The customer chose express shipping.",
                    "The order goes out by express.",
                    "Express shipping was requested for the order.",
                    "The customer paid extra for express delivery.",
                    "Standard shipping is fine for the customer.",
                    "The customer did not ask for express shipping.",
                    "The order goes out with standard shipping.",
                    "No express delivery is needed for the order.",
                ],
            ),
        ],
    },
    Domain {
        noun: "meeting",
        tool: "schedule_meeting",
        description: "Schedule a meeting.",
        fields: [
            distracted(
                "organizer",
                Source::Person,
                "full name of the person who called the meeting",
                &["{v} called the meeting.", "The meeting was called by {v}."],
                "{d} forwarded the invitation from {v}, who called the meeting.",
                None,
            ),
            field(
                "topic",
                Source::Topic,
                "subject of the meeting",
                &["The meeting is about the {v}.", "The agenda of the meeting is the {v}.", "The meeting will cover the {v}."],
            ),
            distracted(
                "date",
                Source::Date,
                "date of the meeting, as YYYY-MM-DD",
                &["The meeting is on {v}.", "The meeting takes place on {v}."],
                "The meeting moved from {d} to {v}.",
                None,
            ),
            distracted(
                "start_time",
                Source::Clock,
                "start time, as HH:MM on a 24-hour clock",
                &["The meeting starts at {v}.", "The meeting begins at {v}."],
                "The meeting starts at {v} instead of {d}.",
                None,
            ),
            field(
                "duration_minutes",
                Source::Minutes,
                "length of the meeting in minutes",
                &["The meeting lasts {v}.", "The meeting is planned to last {v}.", "The meeting runs for {v}."],
            ),
            field(
                "room",
                Source::Code("R-", 3),
                "code of the room it is held in",
                &["The meeting is in room {v}.", "The meeting is held in room {v}."],
            ),
            distracted(
                "attendees",
                Source::Count(2, 40),
                "number of people who accepted",
                &["{v} people accepted the invitation.", "The meeting has {v} confirmed attendees."],
                "{d} people were invited and {v} accepted.",
                Some(Rank::Above),
            ),
            field(
                "online",
                Source::Flag,
                "whether the meeting has a video link",
                &[
                    "The meeting has a video link.",
                    "People can join the meeting online.",
                    "The meeting is also streamed by video.",
                    "Remote attendees can join the meeting by video call.",
                    "The meeting is in person only.",
                    "There is no video link for the meeting.",
                    "Nobody can join the meeting remotely.",
                    "The meeting is not streamed online.",
                ],
            ),
        ],
    },
    Domain {
        noun: "payment",
        tool: "register_payment",
        description: "Register a payment received.",
        fields: [
            distracted(
                "company",
                Source::Company,
                "name of the company that paid",
                &["The payment comes from {v}.", "{v} made the payment.", "The payer is {v}."],
                "The payment comes from {v}, not from its sister company {d}.",
                None,
            ),
            distracted(
                "invoice",
                Source::Code("INV-", 4),
                "reference of the invoice the payment settles",
                &["The payment settles invoice {v}.", "The payment is for invoice {v}."],
                "The payment settles invoice {v}; invoice {d} is still open.",
                None,
            ),
            distracted(
                "amount",
                Source::Money(1_000, 9_999_999),
                "amount paid, as a number",
                &["The amount paid is {v}.", "{v} has been paid."],
                "The invoice total is {d}, of which {v} has been paid.",
                Some(Rank::Above),
            ),
            FieldDef {
                may_be_absent: false,
                ..field(
                    "currency",
                    Source::Currency,
                    "currency of the payment",
                    &["The payment is in {v}.", "The payment was made in {v}.", "The amounts are in {v}.", "The company paid in {v}."],
                )
            },
            field(
                "due_date",
                Source::Date,
                "date the invoice was due, as YYYY-MM-DD",
                &["The invoice was due on {v}.", "Payment was due by {v}."],
            ),
            distracted(
                "paid_on",
                Source::Date,
                "date the payment arrived, as YYYY-MM-DD",
                &["The payment arrived on {v}.", "The money came in on {v}."],
                "The payment was sent on {d} and arrived on {v}.",
                Some(Rank::Below),
            ),
            distracted(
                "contact",
                Source::Person,
                "full name of the person to contact about the payment",
                &["Questions about the payment go to {v}.", "{v} is the contact for the payment."],
                "{d} has left the company; questions about the payment now go to {v}.",
                None,
            ),
            field(
                "by_card",
                Source::Flag,
                "whether the payment was made by card",
                &[
                    "The payment was made by card.",
                    "The company paid by card.",
                    "The payment was charged to a credit card.",
                    "A company card was used for the payment.",
                    "The payment came by bank transfer.",
                    "The company paid by bank transfer.",
                    "The money was sent as a bank transfer.",
                    "No card was used for the payment.",
                ],
            ),
        ],
    },
];
