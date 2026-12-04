import { createReadStream } from "node:fs";
import { realpath, stat } from "node:fs/promises";
import { createServer } from "node:http";
import { isAbsolute, extname, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { InvalidProfileError, metadata, predictProfile } from "./predict.mjs";

const webRoot = fileURLToPath(new URL("../dist", import.meta.url));
const bodyLimit = 8192;
const mimeTypes = {
  ".css": "text/css; charset=utf-8",
  ".html": "text/html; charset=utf-8",
  ".ico": "image/x-icon",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".js": "text/javascript; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".ttf": "font/ttf",
  ".webp": "image/webp",
  ".woff2": "font/woff2",
};

class RequestError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

function sendJson(response, status, data) {
  response.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
  });
  response.end(JSON.stringify(data));
}

function readProfile(request) {
  const contentType = request.headers["content-type"]?.split(";")[0].trim().toLowerCase();
  if (contentType !== "application/json") {
    request.resume();
    throw new RequestError(415, "Send the profile as JSON.");
  }
  if (Number(request.headers["content-length"]) > bodyLimit) {
    request.resume();
    throw new RequestError(413, "Profile payload is too large.");
  }

  return new Promise((resolveMatch, rejectMatch) => {
    const chunks = [];
    let bytes = 0;
    request.on("data", (chunk) => {
      bytes += chunk.length;
      if (bytes > bodyLimit) {
        chunks.length = 0;
        rejectMatch(new RequestError(413, "Profile payload is too large."));
      } else {
        chunks.push(chunk);
      }
    });
    request.once("error", rejectMatch);
    request.once("end", () => {
      if (bytes > bodyLimit) return;
      try {
        resolveMatch(JSON.parse(Buffer.concat(chunks).toString("utf8")));
      } catch {
        rejectMatch(new RequestError(400, "Could not read the profile JSON."));
      }
    });
  });
}

function withinDirectory(directory, path) {
  const child = relative(directory, path);
  return !isAbsolute(child) && child !== ".." && !child.startsWith(`..${sep}`);
}

async function sendFile(request, response, pathname, directory) {
  let requestedPath;
  try {
    requestedPath = decodeURIComponent(pathname);
  } catch {
    throw new RequestError(400, "Invalid path.");
  }

  if (requestedPath === "/") requestedPath = "/index.html";
  if (requestedPath.includes("\0") || requestedPath.includes("\\") || requestedPath.includes(":")) {
    throw new RequestError(400, "Invalid path.");
  }
  const location = resolve(directory, `.${requestedPath}`);
  if (!withinDirectory(directory, location)) {
    throw new RequestError(404, "Page not found.");
  }

  let asset;
  let info;
  try {
    const root = await realpath(directory);
    asset = await realpath(location);
    if (!withinDirectory(root, asset)) throw new RequestError(404, "Page not found.");
    info = await stat(asset);
  } catch (error) {
    if (error.code === "ENOENT" || error.code === "ENOTDIR") {
      throw new RequestError(404, "Page not found.");
    }
    throw error;
  }

  const type = mimeTypes[extname(asset).toLowerCase()];
  if (!info.isFile() || !type) throw new RequestError(404, "Page not found.");

  response.writeHead(200, {
    "Content-Type": type,
    "Content-Length": info.size,
    "Cache-Control": extname(asset) === ".html" ? "no-cache" : "public, max-age=3600",
    "X-Content-Type-Options": "nosniff",
  });
  if (request.method === "HEAD") {
    response.end();
  } else {
    const stream = createReadStream(asset);
    stream.on("error", () => response.destroy());
    response.on("close", () => stream.destroy());
    stream.pipe(response);
  }
}

function allowMethod(request, response, methods) {
  if (methods.includes(request.method)) return true;
  response.setHeader("Allow", methods.join(", "));
  request.resume();
  sendJson(response, 405, { error: "Method not allowed." });
  return false;
}

export function createStudentServer({ siteRoot = webRoot } = {}) {
  return createServer({ requestTimeout: 15000 }, async (request, response) => {
    try {
      const { pathname } = new URL(request.url, "http://127.0.0.1");
      if (pathname === "/api/meta") {
        if (allowMethod(request, response, ["GET"])) sendJson(response, 200, metadata);
      } else if (pathname === "/api/predict") {
        if (allowMethod(request, response, ["POST"])) {
          const profile = await readProfile(request);
          sendJson(response, 200, predictProfile(profile));
        }
      } else if (pathname.startsWith("/api/")) {
        request.resume();
        sendJson(response, 404, { error: "API route not found." });
      } else if (allowMethod(request, response, ["GET", "HEAD"])) {
        await sendFile(request, response, pathname, siteRoot);
      }
    } catch (error) {
      if (response.headersSent) {
        response.destroy();
      } else if (error instanceof InvalidProfileError) {
        sendJson(response, 400, { error: error.message });
      } else if (error instanceof RequestError) {
        sendJson(response, error.status, { error: error.message });
      } else {
        console.error("Student Outcomes request failed:", error);
        sendJson(response, 500, { error: "The server could not complete the request." });
      }
    }
  });
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const port = Number(process.env.PORT ?? 4411);
  const host = process.env.HOST ?? "127.0.0.1";
  const server = createStudentServer();
  server.listen(port, host, () => {
    console.log(`Student Outcomes server listening at http://${host}:${port}`);
  });
}
