import { NeuralNetwork, type TrainData } from "../src/network.js";

const network = NeuralNetwork.build(2, [
    { size: 4, activation: "tanh" },
    { size: 1, activation: "sigmoid" },
]);

const xor: TrainData = [
    [[0, 0], [0]],
    [[0, 1], [1]],
    [[1, 0], [1]],
    [[1, 1], [0]],
];

network.train(xor, 100000, 0.05);
network.save("models/xor.json");

for (const [input, output] of xor) {
    console.log(`For inputs: (${input}), predicted: ${network.predict(...input)[0].toFixed(4)}, expected: ${output[0]}`);
}
