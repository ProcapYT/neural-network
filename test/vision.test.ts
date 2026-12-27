import { NeuralNetwork, type TrainData } from "../src/network.js";
import fs from "node:fs/promises";
import path from "node:path";

interface FileStructure {
    data: Array<number>,
}

const dataPath = path.join(import.meta.dirname, "..", "data");

const trainData: TrainData = [];

for (const filename of await fs.readdir(dataPath)) {
    const rawContent = await fs.readFile(path.join(dataPath, filename), "utf-8");
    const content: FileStructure = JSON.parse(rawContent);

    const output = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    output[Number(filename[0])] = 1;

    for (let i = 0; i < Math.floor((content.data.length - 1) / 784); i++) {
        const slice = content.data.slice(i * 784, (i + 1) * 784);
        trainData.push([slice, output]);
    }
}

const network = NeuralNetwork.build(784, [
    { size: 128, activation: "relu" },
    { size: 64, activation: "relu" },
    { size: 10, activation: "sigmoid" }
]);

network.train(trainData, 50, 0.01);
network.save("models/vision.json");
