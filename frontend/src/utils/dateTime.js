const istTimestampFormatter = new Intl.DateTimeFormat("en-US", {
  timeZone: "Asia/Kolkata",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hourCycle: "h23",
});

export function formatTimestampIST(timestamp) {
  if (timestamp === null || timestamp === undefined || timestamp === "") return "—";

  const rawTimestamp = String(timestamp).trim();
  if (!rawTimestamp) return "—";

  let isoTimestamp = rawTimestamp.replace(" ", "T");
  isoTimestamp = isoTimestamp.replace(
    /(\.\d{3})\d+(?=Z|[+-]\d{2}:?\d{2}|$)/i,
    "$1"
  );

  if (/^\d{4}-\d{2}-\d{2}$/.test(isoTimestamp)) {
    isoTimestamp += "T00:00:00Z";
  } else if (!/(?:Z|[+-]\d{2}:?\d{2})$/i.test(isoTimestamp)) {
    isoTimestamp += "Z";
  }

  const date = new Date(isoTimestamp);
  if (Number.isNaN(date.getTime())) return "—";

  const parts = Object.fromEntries(
    istTimestampFormatter
      .formatToParts(date)
      .filter(({ type }) => type !== "literal")
      .map(({ type, value }) => [type, value])
  );

  return `${parts.year}-${parts.month}-${parts.day} ${parts.hour}:${parts.minute}:${parts.second}`;
}
