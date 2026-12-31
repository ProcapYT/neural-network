import fs from "node:fs/promises";

export function getArgv(key: string): string | null {
    const argvs = process.argv;
    const keyIndex = argvs.indexOf(key);

    if (keyIndex == -1) {
        return null;
    }

    if (argvs.length == keyIndex + 1) {
        return null;
    }

    return argvs[keyIndex + 1];
}

export async function exists(path: string): Promise<boolean> {
    try {
        await fs.access(path);
        return true;
    } catch {
        return false;
    }
}

export function formatNumber(value: number): string {
    const SUFFIXES = ["", "K", "M", "B", "T"];
    if (!Number.isFinite(value)) return String(value);

    let scaled = Math.abs(value);
    let tier = 0;

    // 999.5 and up would round to "1000", so move to the next suffix
    while (scaled >= 999.5 && tier < SUFFIXES.length - 1) {
        scaled /= 1000;
        tier++;
    }

    let text = scaled.toFixed(1);

    // two or more integer digits: drop the decimal
    if (Number(text) >= 10) text = scaled.toFixed(0);

    const sign = value < 0 && Number(text) !== 0 ? "-" : "";
    return sign + text + SUFFIXES[tier];
}

// Randomly rotates and scales an image for better results when training
export function rotateScaleImage(image: number[]): number[] {
    const angle = (Math.random() - 0.5) * 24 * Math.PI / 180; // ±12°
    const scale = 0.8 + Math.random() * 0.3; // 0.8 to 1.1
    const dx = Math.floor(Math.random() * 5) - 2; // ±2 px
    const dy = Math.floor(Math.random() * 5) - 2;
    const cos = Math.cos(angle) / scale;
    const sin = Math.sin(angle) / scale;

    const pixel = (x: number, y: number) =>
        x < 0 || y < 0 || x > 27 || y > 27 ? 0 : image[y * 28 + x]!;

    return Array.from({ length: 784 }, (_, i) => {
        // find where this output pixel comes from in the original
        const u = (i % 28) - 13.5 - dx;
        const v = Math.floor(i / 28) - 13.5 - dy;
        const x = cos * u + sin * v + 13.5;
        const y = -sin * u + cos * v + 13.5;

        const x0 = Math.floor(x), y0 = Math.floor(y);
        const fx = x - x0, fy = y - y0;

        // bilinear interpolation
        return (pixel(x0, y0) * (1 - fx) + pixel(x0 + 1, y0) * fx) * (1 - fy)
            + (pixel(x0, y0 + 1) * (1 - fx) + pixel(x0 + 1, y0 + 1) * fx) * fy;
    });
}
