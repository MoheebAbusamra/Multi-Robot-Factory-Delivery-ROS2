cmake_minimum_required(VERSION 3.16)
project(factory_navigation_rust LANGUAGES C)

# Builds the Rust crate with cargo (rustup's ~/.cargo/bin is searched too) and installs the shared
# library where Python's native_navigation.py looks for it.
find_package(ament_cmake REQUIRED)
find_program(CARGO cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)

set(CARGO_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/cargo")
set(RUST_LIBRARY "${CARGO_TARGET_DIR}/release/libfactory_navigation_rust.so")
file(GLOB RUST_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/*.rs")
add_custom_command(
  OUTPUT "${RUST_LIBRARY}"
  COMMAND "${CMAKE_COMMAND}" -E env --unset=MAKEFLAGS --unset=MFLAGS "${CARGO}" build --release --offline
          --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml" --target-dir "${CARGO_TARGET_DIR}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml" ${RUST_SOURCES}
  COMMENT "cargo build --release (factory_navigation_rust)"
  VERBATIM)
add_custom_target(factory_navigation_rust ALL DEPENDS "${RUST_LIBRARY}")
install(FILES "${RUST_LIBRARY}" DESTINATION lib)
ament_package()
