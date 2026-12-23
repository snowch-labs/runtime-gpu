// Lab-specific wording and names for the GPU device, passed to the worker as
// the deviceConfig field of each message. Without one, the device uses the
// course-neutral defaults below. A worker keeps the configuration it first
// loaded the toolchain with; a different one needs a fresh worker.
//
//   unavailableDeviceFunctionAdvice  sentence appended to the error for a
//                                    device function the browser lacks
//   moduleAliases                    extra import names for Numba's modules:
//                                    {"alias": "numba" | "numba.types"}
export const defaultDeviceConfig = Object.freeze({
  unavailableDeviceFunctionAdvice: "",
  moduleAliases: Object.freeze({}),
});

const aliasTargets = new Set(["numba", "numba.types"]);
const moduleName = /^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$/;

// Return a complete, frozen configuration, or throw if `config` is not valid.
export function deviceConfig(config = {}) {
  if (!config || typeof config !== "object" || Array.isArray(config)) {
    throw Error("The device configuration must be an object.");
  }
  const known = new Set(Object.keys(defaultDeviceConfig));
  const unknown = Object.keys(config).find((key) => !known.has(key));
  if (unknown) throw Error(`Unknown device configuration field: ${unknown}.`);
  const advice = config.unavailableDeviceFunctionAdvice ?? defaultDeviceConfig.unavailableDeviceFunctionAdvice;
  if (typeof advice !== "string" || advice.length > 200 || /[\n\r]/.test(advice)) {
    throw Error("unavailableDeviceFunctionAdvice must be one line of at most 200 characters.");
  }
  const aliases = config.moduleAliases ?? defaultDeviceConfig.moduleAliases;
  if (!aliases || typeof aliases !== "object" || Array.isArray(aliases)) {
    throw Error("moduleAliases must map module names to \"numba\" or \"numba.types\".");
  }
  for (const [alias, target] of Object.entries(aliases)) {
    if (!moduleName.test(alias) || alias === "numba" || alias.startsWith("numba.") || !aliasTargets.has(target)) {
      throw Error(`moduleAliases: cannot alias ${alias} to ${target}.`);
    }
  }
  return Object.freeze({
    unavailableDeviceFunctionAdvice: advice,
    moduleAliases: Object.freeze({ ...aliases }),
  });
}
