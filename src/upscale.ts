import { NeuralNetwork, type TrainData } from "./network.js";
import { getArgv, exists, rotateScaleImage } from "./utils.js";
import fs from "node:fs/promises";
import path from "node:path";
import { PNG } from "pngjs";

const visionModelPath = getArgv("--vision") ?? path.join("models", "vision.json");
const upscaleModelPath = getArgv("--upscale") ?? path.join("models", "upscale.json");
const inputPath = getArgv("--input");

if (inputPath == null) {
    console.log("Please specify an input path with --input");
    process.exit(1);
}

const inputImage = PNG.sync.read(await fs.readFile(inputPath));

if (inputImage.width != 28 || inputImage.height != 28) {
    console.log(`The image must have a size of 28x28, got ${inputImage.width}x${inputImage.height}`);
    process.exit(1);
}

let vision: NeuralNetwork = NeuralNetwork.build(784, [
    { size: 128, activation: "relu" },
    { size: 64, activation: "relu" },
    { size: 10, activation: "sigmoid" }
]);

let upscale: NeuralNetwork = NeuralNetwork.build(10, [
    { size: 128, activation: "relu" },
    { size: 512, activation: "relu" },
    { size: 4096, activation: "sigmoid" }
]);

if (await exists(visionModelPath)) {
    vision = await NeuralNetwork.load(visionModelPath);
} else {
    console.warn("Could not find vision model, creating a new one");
    const visionDataPath = path.join("train_data", "vision");

    const trainData: TrainData = [];

    for (const filename of await fs.readdir(visionDataPath)) {
        const filePath = path.join(visionDataPath, filename);
        const digit = Number(filename[0]); // 0.json -> 0, 1.json -> 1, ..., 9.json -> 9

        // Prepare outputs
        const outputs = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        outputs[digit] = 1;

        // Prepare inputs
        const fileData: Array<number> = JSON.parse(await fs.readFile(filePath, "utf-8")).data;

        // Divide by each image (28x28)
        for (let i = 0; i < Math.floor(fileData.length / 784); i++) {
            const inputs = fileData.slice(i * 784, (i + 1) * 784);
            trainData.push([inputs, outputs]);
        }
    }

    for (let i = 0; i < 50; i++) {
        const rotated: TrainData = trainData.map(d => [rotateScaleImage(d[0]), d[1]]);
        const epochLoss = vision.train(rotated, 1, 0.01, true);
        console.log(`Epoch ${i + 1}, loss: ${epochLoss}`);
    }

    await vision.save(visionModelPath);
}

if (await exists(upscaleModelPath)) {
    upscale = await NeuralNetwork.load(upscaleModelPath);
} else {
    console.warn("Could not find upscale model, creating a new one");
    const upscaleDataPath = path.join("train_data", "upscale", "digits.json");

    const trainData: TrainData = [];

    const fileData: Array<Array<number>> = JSON.parse(await fs.readFile(upscaleDataPath, "utf-8"));

    for (let i = 0; i < fileData.length; i++) {
        // Prepare inputs
        const inputs = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        inputs[i] = 1;

        // Prepare outputs
        const outputs = fileData[i];

        trainData.push([inputs, outputs]);
    }

    upscale.train(trainData, 200, 0.01);
    await upscale.save(upscaleModelPath);
}

const inputImageData: Array<number> = [];

for (let i = 0; i < inputImage.data.length; i += 4) {
    inputImageData.push(inputImage.data[i] / 255); // rgb are all the same so read only r
}

const prediction = vision.predict(...inputImageData);
const imgData = upscale.predict(...prediction);

const png = new PNG({
    width: 64,
    height: 64,
    colorType: 6
});

for (let i = 0; i < imgData.length; i++) {
    const idx = i * 4;
    png.data[idx] = imgData[i] * 255;
    png.data[idx + 1] = imgData[i] * 255;
    png.data[idx + 2] = imgData[i] * 255;
    png.data[idx + 3] = 255;
}

// Create and write to output folder
await fs.mkdir("output", { recursive: true });
await fs.writeFile(`output/${path.basename(inputPath)}`, PNG.sync.write(png));
