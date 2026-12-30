import {
  OcrEngine,
  OcrEngineInit,
  default as initOcrLib,
} from "../../dist/ocrs.js";

// Models downloaded by `ocrs/examples/download-models.sh`.
const MODELS_URL = new URL("../../../ocrs/examples/", import.meta.url);

async function fetchModel(name) {
  const response = await fetch(new URL(name, MODELS_URL));
  if (!response.ok) {
    throw new Error(`Failed to fetch ${name} (status ${response.status})`);
  }
  return new Uint8Array(await response.arrayBuffer());
}

async function createEngine() {
  const [detectionModel, recognitionModel] = await Promise.all([
    fetchModel("text-detection.onnx"),
    fetchModel("text-recognition.onnx"),
    initOcrLib(),
  ]);

  const init = new OcrEngineInit();
  init.setDetectionModel(detectionModel);
  init.setRecognitionModel(recognitionModel);
  return new OcrEngine(init);
}

/** Return the lines of text in an `ImageData`. */
function recognizeText(engine, image) {
  const input = engine.loadImage(image.width, image.height, image.data);
  return engine
    .getTextLines(input)
    .map((line) => ({
      text: line.text(),
      words: line.words().map((word) => ({
        text: word.text(),
        corners: word.rotatedRect().corners(),
      })),
    }))
    .filter((line) => line.text);
}

// The library may throw strings rather than `Error`s.
function postError(err) {
  postMessage({ type: "error", message: err.message ?? String(err) });
}

const enginePromise = createEngine();
enginePromise.then(() => postMessage({ type: "ready" }), postError);

onmessage = async ({ data: image }) => {
  try {
    const engine = await enginePromise;
    const start = performance.now();
    const lines = recognizeText(engine, image);
    postMessage({ type: "result", lines, duration: performance.now() - start });
  } catch (err) {
    postError(err);
  }
};
