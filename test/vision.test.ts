import { NeuralNetwork, type TrainData } from "../src/network.js";
import fs from "node:fs/promises";
import path from "node:path";
import { rotateScaleImage } from "../src/utils.js";

interface FileStructure {
    data: Array<number>,
}

const dataPath = "data/vision";

const trainData: TrainData = [];

for (const filename of await fs.readdir(dataPath)) {
    const rawContent = await fs.readFile(path.join(dataPath, filename), "utf-8");
    const content: FileStructure = JSON.parse(rawContent);

    const output = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    output[Number(filename[0])] = 1;

    for (let i = 0; i < Math.floor(content.data.length / 784); i++) {
        const slice = content.data.slice(i * 784, (i + 1) * 784);
        trainData.push([slice, output]);
    }
}

const network = NeuralNetwork.build(784, [
    { size: 128, activation: "relu" },
    { size: 64, activation: "relu" },
    { size: 10, activation: "sigmoid" }
]);

// Rotate and scale the images slightly for better precision
for (let i = 0; i < 50; i++) {
    const rotated: TrainData = trainData.map(d => [rotateScaleImage(d[0]), d[1]]);
    const epochLoss = network.train(rotated, 1, 0.01, true);
    console.log(`Epoch ${i + 1}, loss: ${epochLoss}`);
}

network.save("models/vision.json");
