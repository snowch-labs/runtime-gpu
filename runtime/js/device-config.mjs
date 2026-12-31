// SPDX-License-Identifier: MIT
// A course's own wording and names, passed as config in start. Without them the
// runtime uses the neutral defaults below.
//
//   unavailableDeviceFunctionAdvice  sentence appended to the error for a
//                                    device function the browser lacks
//   moduleAliases                    extra import names for Numba's modules, or for
//                                    the settings of the modelled timeline:
//                                    {"alias": "numba" | "numba.types" | "gpu_model"}
//   docs                             a course's own words for help(), by dotted name:
//                                    {"numba.cuda.jit": "text"}. help() shows them
//                                    first, then the object's own description
export const defaultDeviceConfig = Object.freeze({
  unavailableDeviceFunctionAdvice: "",
  moduleAliases: Object.freeze({}),
  docs: Object.freeze({}),
});

const aliasTargets = new Set(["numba", "numba.types", "gpu_model"]);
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
    throw Error("moduleAliases must map module names to \"numba\", \"numba.types\" or \"gpu_model\".");
  }
  for (const [alias, target] of Object.entries(aliases)) {
    if (!moduleName.test(alias) || alias === "numba" || alias.startsWith("numba.") || alias === "gpu_model" || !aliasTargets.has(target)) {
      throw Error(`moduleAliases: cannot alias ${alias} to ${target}.`);
    }
  }
  const docs = config.docs ?? defaultDeviceConfig.docs;
  if (!docs || typeof docs !== "object" || Array.isArray(docs)) {
    throw Error("docs must map dotted names, such as numba.cuda.jit, to text.");
  }
  if (Object.keys(docs).length > 500) throw Error("docs may name at most 500 objects.");
  for (const [name, text] of Object.entries(docs)) {
    if (!moduleName.test(name) || name.length > 200) throw Error(`docs: ${name.slice(0, 200)} is not a dotted name of at most 200 characters.`);
    if (typeof text !== "string" || !text.trim() || text.length > 4000) {
      throw Error(`docs: the text for ${name} must be a text of 1 to 4,000 characters.`);
    }
  }
  return Object.freeze({
    unavailableDeviceFunctionAdvice: advice,
    moduleAliases: Object.freeze({ ...aliases }),
    docs: Object.freeze({ ...docs }),
  });
}
