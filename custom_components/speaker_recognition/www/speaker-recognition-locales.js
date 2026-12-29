// Static labels and patterns are translated before any household data is inserted.
const de = {
  "Voices": "Stimmen",
  "Review": "Prüfen",
  "Test": "Test",
  "Settings": "Optionen",
};

export function translate(language, pattern, values = {}) {
  const message = language?.split("-")[0] === "de" && Object.hasOwn(de, pattern)
    ? de[pattern] : pattern;
  return message.replace(/\{(\w+)\}/g, (match, key) => values[key] ?? match);
}
