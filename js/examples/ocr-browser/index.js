const fileInput = document.getElementById("file");
const status = document.getElementById("status");
const textOutput = document.getElementById("text");
const canvas = document.getElementById("canvas");
const context = canvas.getContext("2d", { willReadFrequently: true });

// OCR can take several seconds, so run it in a worker to avoid blocking the UI.
const worker = new Worker(new URL("./worker.js", import.meta.url), {
  type: "module",
});

worker.onmessage = ({ data }) => {
  switch (data.type) {
    case "ready":
      status.textContent = "Ready";
      break;
    case "result":
      status.textContent = `Found ${data.lines.length} lines in ${Math.round(data.duration)}ms`;
      showResult(data.lines);
      break;
    case "error":
      status.textContent = `Error: ${data.message}`;
      break;
  }
  fileInput.disabled = false;
};

/** Display recognized text and draw boxes around the words in the image. */
function showResult(lines) {
  textOutput.textContent = lines.map((line) => line.text).join("\n");

  context.strokeStyle = "red";
  context.lineWidth = Math.max(1, canvas.width / 800);
  for (const line of lines) {
    for (const { corners } of line.words) {
      context.beginPath();
      for (let i = 0; i < corners.length; i += 2) {
        context.lineTo(corners[i], corners[i + 1]);
      }
      context.closePath();
      context.stroke();
    }
  }
}

fileInput.onchange = async () => {
  const file = fileInput.files[0];
  if (!file) {
    return;
  }

  textOutput.textContent = "";

  try {
    const bitmap = await createImageBitmap(file);
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    context.drawImage(bitmap, 0, 0);
  } catch (err) {
    status.textContent = `Unable to read image: ${err.message}`;
    return;
  }

  status.textContent = "Recognizing text...";
  fileInput.disabled = true;
  worker.postMessage(context.getImageData(0, 0, canvas.width, canvas.height));
};
