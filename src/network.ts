import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { formatNumber } from "./utils.js";

export type ActivationFunction = "relu" | "leaky relu" | "elu" | "tanh" | "sigmoid" | "softplus" | "silu" | "softsign" | "none";
export type NeuronType = "input" | "hidden" | "output";
export type TrainData = Array<Array<Array<number>>>; // [[inputs, outputs], [inputs, outputs], ...]
export interface LayerData {
    size: number,
    activation: ActivationFunction,
}

interface ExportNeuron {
    id: string,
    layer: number,
    bias: number,
    activation: ActivationFunction,
}

interface ExportConnection {
    from: string,
    to: string,
    weight: number,
}

export interface ExportNetworkData {
    neurons: Array<ExportNeuron>
    connections: Array<ExportConnection>
}

export class Neuron {
    id: string;
    connections: Array<Connection>; // Stores the connections forwards (this is the fromNeuron)
    backConnections: Array<Connection>; // Stores the connections backwards (this is the toNeuron)
    bias: number;
    activationFunction: ActivationFunction;
    neuronType: NeuronType;
    value: number = 0;
    input: number = 0; // Pre activation value
    delta: number = 0; // Shows how much this neuron affects the output

    constructor(connections: Array<Connection>, backConnections: Array<Connection>, bias: number, activationFunction: ActivationFunction, neuronType: NeuronType, id: string | undefined = undefined) {
        this.id = id ?? crypto.randomUUID();
        this.connections = connections;
        this.backConnections = backConnections;
        this.bias = bias;
        this.activationFunction = activationFunction;
        this.neuronType = neuronType;
    }

    // Adds the bias and applies the activation funcion
    activate() {
        this.value += this.bias;
        this.input = this.value;

        switch (this.activationFunction) {
            case "relu":
                this.value = this.value < 0 ? 0 : this.value;
                break;
            case "leaky relu":
                this.value = Math.max(0.01 * this.value, this.value);
                break;
            case "elu":
                this.value = this.value > 0 ? this.value : Math.exp(this.value) - 1;
                break;
            case "tanh":
                this.value = Math.tanh(this.value);
                break;
            case "sigmoid":
                this.value = 1 / (1 + Math.exp(-this.value));
                break;
            case "softplus":
                this.value = Math.log(1 + Math.exp(this.value));
                break;
            case "silu":
                this.value = this.value / (1 + Math.exp(-this.value));
                break;
            case "softsign":
                this.value = this.value / (1 + Math.abs(this.value));
                break;
            // "none" does nothing so skip it
        }
    }

    // Returns the value of f'(z), f(z) being the activation function of this neuron
    getActivationDerivative(z: number): number {
        switch (this.activationFunction) {
            case "relu":
                return z > 0 ? 1 : 0;
            case "leaky relu":
                return z > 0 ? 1 : 0.01;
            case "elu":
                return z > 0 ? 1 : Math.exp(z);
            case "tanh": {
                const a = Math.tanh(z);
                return 1 - a * a;
            }
            case "sigmoid": {
                const a = 1 / (1 + Math.exp(-z));
                return a * (1 - a);
            }
            case "softplus":
                return 1 / (1 + Math.exp(-z));
            case "silu": {
                const s = 1 / (1 + Math.exp(-z));
                return s + z * s * (1 - s);
            }
            case "softsign":
                return 1 / Math.pow(1 + Math.abs(z), 2);
            case "none":
                return 1;
        }
    }

    // Propagates the current value to all connected neurons forwards
    propagate() {
        for (const conn of this.connections) {
            conn.toNeuron.value += this.value * conn.weight;
        }
    }

    // Calculates the value in the current neuron from the previous ones
    calculate() {
        this.free();

        for (const conn of this.backConnections) {
            this.value += conn.fromNeuron.value * conn.weight;
        }

        this.activate();
    }

    // Frees the stored value in this neuron
    free() {
        this.value = 0;
    }
}

export class Connection {
    weight: number;
    fromNeuron: Neuron;
    toNeuron: Neuron;
    gradient: number = 0; // Shows how important this connection is to the output

    constructor(weight: number, fromNeuron: Neuron, toNeuron: Neuron) {
        this.weight = weight;
        this.fromNeuron = fromNeuron;
        this.toNeuron = toNeuron;
    }
}

export class NeuralNetwork {
    layers: Array<Array<Neuron>>;
    parameters: number;

    constructor(layers: Array<Array<Neuron>>) {
        this.layers = layers;
        this.parameters = 0;

        for (let i = 0; i < layers.length - 1; i++) {
            const neurons = layers[i].length;
            const nextNeurons = layers[i + 1].length;
            this.parameters += neurons * nextNeurons + nextNeurons;
        }
    }

    // Runs the entire network and returns an array with the output values in order
    predict(...inputs: Array<number>): Array<number> {
        const inputNeurons = this.layers[0];
        const outputNeurons = this.layers[this.layers.length - 1];

        if (inputNeurons.length == 0) {
            throw new Error("[Neural Network] Unfinished construction, no input neurons were provided");
        }

        if (outputNeurons.length == 0) {
            throw new Error("[Neural Network] Unfinished construction, no output neurons were provided");
        }

        if (inputNeurons.length != inputs.length) {
            throw new Error(`[Neural Network] Inputs list should have the same length as input neurons there are, expected ${inputNeurons.length}, found ${inputs.length}`);
        }

        for (let i = 0; i < inputs.length; i++) {
            inputNeurons[i].value = inputs[i];
        }

        for (let i = 1; i < this.layers.length; i++) {
            for (let j = 0; j < this.layers[i].length; j++) {
                this.layers[i][j].calculate();
            }
        }

        return outputNeurons.map(n => n.value);
    }

    // Base training algorithm
    backPropagation(inputs: Array<number>, targetOutputs: Array<number>, learningRate: number = 0.1) {
        const inputNeurons = this.layers[0];
        const outputNeurons = this.layers[this.layers.length - 1];

        if (inputNeurons.length != inputs.length) {
            throw new Error(`[Back Propagation] input length must be the same as input neuron length, got ${inputs.length}, expected ${inputNeurons.length}`);
        }

        if (outputNeurons.length != targetOutputs.length) {
            throw new Error(`[Back Propagation] target output length must be the same as output neuron length, got ${targetOutputs.length}, expected ${outputNeurons.length}`);
        }

        this.predict(...inputs);

        let loss = 0;

        // Output neurons work a bit differently than hidden, update deltas and biases before
        for (let i = 0; i < outputNeurons.length; i++) {
            const neuron = outputNeurons[i];
            const predicted = neuron.value;
            const target = targetOutputs[i];
            loss += (target - predicted) ** 2;

            neuron.delta = (predicted - target) * neuron.getActivationDerivative(neuron.input);
            neuron.bias -= learningRate * neuron.delta;

            for (let j = 0; j < neuron.backConnections.length; j++) {
                const conn = neuron.backConnections[j];
                conn.gradient = neuron.delta * conn.fromNeuron.value;
            }
        }

        loss *= 0.5;

        // Only hidden layers, skipping input and output, update deltas and biases as well
        for (let i = this.layers.length - 2; i >= 1; i--) {
            const hiddenLayer = this.layers[i];

            for (let j = 0; j < hiddenLayer.length; j++) {
                const neuron = hiddenLayer[j];
                let error = 0;

                for (let k = 0; k < neuron.connections.length; k++) {
                    const conn = neuron.connections[k];
                    error += conn.weight * conn.toNeuron.delta;
                }

                neuron.delta = error * neuron.getActivationDerivative(neuron.input);
                neuron.bias -= learningRate * neuron.delta;

                for (let k = 0; k < neuron.backConnections.length; k++) {
                    const conn = neuron.backConnections[k];
                    conn.gradient = neuron.delta * conn.fromNeuron.value;
                }
            }
        }

        // Update weights of all connections
        for (let i = 0; i < this.layers.length; i++) {
            const layer = this.layers[i];

            for (let j = 0; j < layer.length; j++) {
                const neuron = layer[j];

                for (let k = 0; k < neuron.connections.length; k++) {
                    const conn = neuron.connections[k];
                    conn.weight -= learningRate * conn.gradient;
                }
            }
        }

        return loss;
    }

    train(trainData: TrainData, epochs: number, learningRate: number = 0.1, quiet: boolean = false) {
        let lastLoss = 0;

        for (let i = 0; i < epochs; i++) {
            let epochLoss = 0;

            // Shuffle the data
            const shuffled = [...trainData];
            for (let j = shuffled.length - 1; j >= 0; j--) {
                const k = Math.floor(Math.random() * (j + 1));
                [shuffled[j], shuffled[k]] = [shuffled[k], shuffled[j]];
            }

            for (let j = 0; j < shuffled.length; j++) {
                epochLoss += this.backPropagation(shuffled[j][0], shuffled[j][1], learningRate);
            }

            epochLoss /= shuffled.length;

            if (!quiet) {
                console.log(`Epoch ${i + 1}, loss: ${epochLoss}`);
            }
            
            lastLoss = epochLoss;
        }

        return lastLoss;
    }

    getExportData(): ExportNetworkData {
        const exportData: ExportNetworkData = { neurons: [], connections: [] };

        for (let i = 0; i < this.layers.length; i++) {
            const layer = this.layers[i];

            for (let j = 0; j < layer.length; j++) {
                const neuron = layer[j];
                exportData.neurons.push({ id: neuron.id, activation: neuron.activationFunction, bias: neuron.bias, layer: i });

                for (let k = 0; k < neuron.connections.length; k++) {
                    const conn = neuron.connections[k];
                    exportData.connections.push({ from: conn.fromNeuron.id, to: conn.toNeuron.id, weight: conn.weight });
                }
            }
        }

        return exportData;
    }

    async save(filePath: string): Promise<void> {
        const exportData = this.getExportData();
        await fs.mkdir(path.dirname(filePath), { recursive: true }); // make sure the path exists before writing the file
        await fs.writeFile(filePath, JSON.stringify(exportData, null, 4), "utf-8");

        console.log(`Saved model ${path.basename(filePath)} (${formatNumber(this.parameters)} parameters)`);
    }

    static loadExportData(data: ExportNetworkData): NeuralNetwork {
        const neurons: Array<Array<Neuron>> = [];
        const neuronIds = new Map<string, Neuron>();

        let maxLayer = 0;

        for (let i = 0; i < data.neurons.length; i++) {
            if (data.neurons[i].layer > maxLayer) {
                maxLayer = data.neurons[i].layer;
            }
        }

        for (let i = 0; i < maxLayer + 1; i++) {
            neurons.push([]);
        }

        for (let i = 0; i < data.neurons.length; i++) {
            const exportNeuron = data.neurons[i];
            const layer = exportNeuron.layer;
            const neuron = new Neuron([], [], exportNeuron.bias, exportNeuron.activation, getTypeFromLayer(layer, maxLayer + 1), exportNeuron.id);
            neurons[layer].push(neuron);
            neuronIds.set(exportNeuron.id, neuron);
        }

        for (let i = 0; i < data.connections.length; i++) {
            const exportConn = data.connections[i];
            let fromNeuron = neuronIds.get(exportConn.from) ?? new Neuron([], [], 0, "none", "hidden");
            let toNeuron = neuronIds.get(exportConn.to) ?? new Neuron([], [], 0, "none", "hidden");

            const conn = new Connection(exportConn.weight, fromNeuron, toNeuron);
            fromNeuron.connections.push(conn);
            toNeuron.backConnections.push(conn);
        }

        return new NeuralNetwork(neurons);
    }

    static async load(filePath: string): Promise<NeuralNetwork> {
        const rawContent = await fs.readFile(filePath, "utf-8");
        const data: ExportNetworkData = JSON.parse(rawContent);
        const network = this.loadExportData(data);

        console.log(`Loaded model ${path.basename(filePath)} (${formatNumber(network.parameters)} parameters)`);
        return network;
    }

    // Builds an untrained network from the number of neurons in each layer
    static build(inputSize: number, layerData: Array<LayerData>) {
        if (layerData.length < 1) {
            throw new Error("[Neural Network Build] there must be at least one layer of input and one of output to be able to build the network");
        }

        const neurons: Array<Array<Neuron>> = [[]];

        // Generate all of the neurons (none of them are connected yet)
        for (let i = 0; i < inputSize; i++) {
            neurons[0].push(new Neuron([], [], 0, "none", "input"));
        }

        for (let i = 0; i < layerData.length; i++) {
            const layer: Array<Neuron> = [];
            const { size, activation } = layerData[i];

            for (let j = 0; j < size; j++) {
                const neuron = new Neuron([], [], 0, activation, i + 1 == layerData.length ? "output" : "hidden");
                layer.push(neuron);
            }

            neurons.push(layer);
        }

        // Generate connections for each layer
        for (let i = 0; i < neurons.length - 1; i++) {
            for (let j = 0; j < neurons[i].length; j++) {
                const fromNeuron = neurons[i][j];

                for (let k = 0; k < neurons[i + 1].length; k++) {
                    const toNeuron = neurons[i + 1][k];

                    // HE initialization for ReLU, Xavier in any other case
                    const fanIn = neurons[i].length;
                    const fanOut = neurons[i + 1].length;

                    const activation = neurons[i + 1][0].activationFunction;

                    const scale = activation == "relu" || activation == "leaky relu" ? Math.sqrt(2 / fanIn) : Math.sqrt(2 / (fanIn + fanOut));
                    const weight = randomNormal() * scale;

                    const conn = new Connection(weight, fromNeuron, toNeuron);

                    fromNeuron.connections.push(conn);
                    toNeuron.backConnections.push(conn);
                }
            }
        }

        const network = new NeuralNetwork(neurons);
        console.log(`Built new model (${formatNumber(network.parameters)} parameters)`);
        return network;
    }
}

function randomNormal(): number {
    const u = Math.random() || Number.EPSILON;
    const v = Math.random();

    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function getTypeFromLayer(layer: number, totalLayers: number): NeuronType {
    if (layer == 0) {
        return "input";
    } else if (layer == totalLayers - 1) {
        return "output";
    } else {
        return "hidden";
    }
}
