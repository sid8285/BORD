import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App.jsx";
import "./styles.css";
import { unlockAudio } from "./chime.js";

// Phones allow sound only after a tap: unlock it on the first one, so a check-in chime can play later.
function unlockOnce() {
  unlockAudio();
  window.removeEventListener("click", unlockOnce);
  window.removeEventListener("touchend", unlockOnce);
}
window.addEventListener("click", unlockOnce);
window.addEventListener("touchend", unlockOnce);

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
