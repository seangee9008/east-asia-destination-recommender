// Loaded in the head, before anything is drawn, so a light page never flashes dark first.
document.documentElement.dataset.theme = (() => { try { return localStorage.getItem("theme") === "light" ? "light" : "dark"; } catch { return "dark"; } })();
