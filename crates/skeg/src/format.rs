use core::fmt;

/// The number of the format in which a state is saved. It comes first, as one byte. It takes no memory while a program runs.
///
/// A state is saved without the names of its numbers, so bytes from another version could be read as something else. If they
/// begin with another number, they are refused.
///
/// Count it up whenever the same bytes would mean something else: another number, another order, another type, or
/// the same number in another unit. Write that into `CHANGELOG.md`. `tests/formats.rs` notices all but the unit.
///
/// It does not know about sizes, such as how many steps a plan has, nor whether the numbers are `f32` or `f64`. A
/// program chooses those itself.
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub(crate) struct Format<const NUMBER: u8>;

/// With its number, for a log.
impl<const NUMBER: u8> fmt::Debug for Format<NUMBER> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Format<{NUMBER}>")
    }
}

#[cfg(feature = "serde")]
mod saved {
    use serde::{
        Deserialize, Deserializer, Serialize, Serializer,
        de::{Error, Expected, Unexpected},
    };

    use super::{Format, fmt};

    impl<const NUMBER: u8> Serialize for Format<NUMBER> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_u8(NUMBER)
        }
    }

    impl<const NUMBER: u8> Expected for Format<NUMBER> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "a state in format {NUMBER}")
        }
    }

    impl<'de, const NUMBER: u8> Deserialize<'de> for Format<NUMBER> {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            let found = u8::deserialize(deserializer)?;
            if found == NUMBER {
                Ok(Self)
            } else {
                Err(D::Error::invalid_value(
                    Unexpected::Unsigned(found.into()),
                    &Self,
                ))
            }
        }
    }
}
