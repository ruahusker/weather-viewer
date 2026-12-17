'use strict';

// Load the self-contained H.264 encoder only for an export. Each worker owns
// one MP4 and is terminated after completion, cancellation or failure.
importScripts('../vendor/h264-mp4-encoder/h264-mp4-encoder.web.js?v=1.0.12');

let encoder;

self.onmessage = async function encodeFrame({data}) {
  try {
    const {width, height, pixels, fps, repeat, last} = data;
    if (!encoder) {
      encoder = await HME.createH264MP4Encoder();
      encoder.width = width;
      encoder.height = height;
      encoder.frameRate = fps;
      encoder.quantizationParameter = 21;
      encoder.speed = 6;
      encoder.initialize();
    }
    // Constant-rate video, independent of how long map rendering takes.
    for (let i = 0; i < repeat; i++) encoder.addFrameRgba(pixels);
    if (!last) {
      self.postMessage({done: false});
      return;
    }
    encoder.finalize();
    const bytes = encoder.FS.readFile(encoder.outputFilename);
    encoder.delete();
    self.postMessage({done: true, bytes}, [bytes.buffer]);
  } catch (error) {
    self.postMessage({error: String(error)});
  }
};
