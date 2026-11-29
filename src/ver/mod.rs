use std::{env, fs, path::PathBuf};

#[macro_export]
macro_rules! versions {
    ($name:ident, $($version:ident),*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        pub enum $name {
            $($version,)*
        }

        // TODO: we should use another method instead
        impl ToString for $name {
            fn to_string(&self) -> String {
                match *self {
                    $(
                        $name::$version => format!("{}/{}", stringify!($name), stringify!($version)),
                    )*
                }
            }
        }
    };
}
pub trait Versioned<V: ToString> {
    fn build(version: &V, path: &str) -> Self;
    fn to_bytes(&self) -> Vec<u8>;
    fn from_bytes(version: &V, path: &str, bytes: &[u8]) -> Self;

    fn should_cache(_version: &V) -> bool {
        true
    }
}

fn get_path<V: ToString, T: Versioned<V>>(version: &V, path: &str) -> PathBuf {
    format!("{}/{}.bin", path, version.to_string()).into()
}

pub fn try_load<V: ToString, T: Versioned<V>>(version: &V, path: &str) -> T {
    let direct_path = get_path::<V, T>(version, path);

    let env_ignore_cache = match env::var("VER_IGNORE_CACHE") {
        Err(_) => false,
        Ok(value) => value.contains(&version.to_string()),
    };
    let should_cache = T::should_cache(version) && !env_ignore_cache;

    if should_cache && let Ok(bytes) = fs::read(&direct_path) {
        return T::from_bytes(version, path, &bytes);
    }

    if should_cache && let Some(parent) = direct_path.parent() {
        println!("info ver creating {:?} {}", parent, version.to_string());
        fs::create_dir_all(parent).unwrap();
    }
    let t = T::build(version, path);
    if should_cache {
        fs::write(&direct_path, t.to_bytes()).unwrap();
    }
    t
}

pub fn load<V: ToString, T: Versioned<V>>(version: &V, path: &str) -> T {
    T::build(version, path)
}

#[allow(dead_code)]
#[cfg(test)]
mod test {
    use super::*;

    struct Test {}

    versions!(TestVersion, V1, V2);

    impl Versioned<TestVersion> for Test {
        fn to_bytes(&self) -> Vec<u8> {
            todo!()
        }

        fn from_bytes(_version: &TestVersion, _path: &str, _bytes: &[u8]) -> Self {
            todo!()
        }

        fn build(version: &TestVersion, path: &str) -> Self {
            if *version == TestVersion::V2 {
                try_load(&TestVersion::V1, path)
            } else {
                todo!()
            }
        }
    }
}
