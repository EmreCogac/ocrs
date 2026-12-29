# Browser example

This example extracts text from an image in the browser. The image is processed
locally, in a Web Worker, and is not uploaded anywhere.

To run it, execute these commands from the root of the repository:

1. Build the library for WebAssembly. This requires
   [just](https://github.com/casey/just), the `wasm32-unknown-unknown` Rust
   target and [wasm-bindgen-cli](https://crates.io/crates/wasm-bindgen-cli). The
   wasm-bindgen-cli version must match the `wasm-bindgen` version in
   `Cargo.lock`.

   ```sh
   just wasm
   ```

2. Download the models:

   ```sh
   (cd ocrs/examples && ./download-models.sh)
   ```

3. Start a web server:

   ```sh
   python3 -m http.server 8000
   ```

4. Open <http://localhost:8000/js/examples/ocr-browser/>

TypeScript definitions for the library are generated in `js/dist/ocrs.d.ts`.
