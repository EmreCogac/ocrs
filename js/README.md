# Ocrs

Ocrs is a library for extracting text from images.

This is an alpha WebAssembly build of the library for use in Node, the browser
and other WebAssembly runtimes.

See the [Ocrs GitHub repository](https://github.com/robertknight/ocrs) for JS
examples and updates.

## Usage

The library does not include models. Download `text-detection.onnx` and
`text-recognition.onnx` using the URLs in
[download-models.sh](https://github.com/robertknight/ocrs/blob/main/ocrs/examples/download-models.sh)
and host them with your application.

```js
import initOcrLib, { OcrEngine, OcrEngineInit } from "@robertknight/ocrs";

// In Node, pass `{ module_or_path: data }`, where `data` is the content of
// `dist/ocrs_bg.wasm`.
await initOcrLib();

const init = new OcrEngineInit();
init.setDetectionModel(detectionModel); // Uint8Array
init.setRecognitionModel(recognitionModel); // Uint8Array
const engine = new OcrEngine(init);

// `imageData` is an `ImageData`, or an object with the same fields.
const image = engine.loadImage(imageData.width, imageData.height, imageData.data);
console.log(engine.getText(image));
```

OCR can take several seconds, so run it in a Web Worker when using the library in
a browser. The package includes TypeScript definitions.
