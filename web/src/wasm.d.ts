// The module that tools/build_wasm.sh creates.
declare module "*/pocketllm.mjs" {
  interface Engine {
    HEAPU8: Uint8Array;
    ccall(name: string, returns: "string" | "number" | null, types: ("string" | "number")[], values: (string | number)[]): never;
  }
  const create: (options: { locateFile: (name: string) => string }) => Promise<Engine>;
  export default create;
}
