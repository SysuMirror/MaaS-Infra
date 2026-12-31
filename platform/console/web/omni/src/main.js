if (typeof localStorage !== "undefined" && localStorage.getItem("sse_infra_theme") === "dark") {
  document.documentElement.setAttribute("data-theme", "dark");
}
import { createApp } from "vue";
import OmniApp from "./OmniApp.vue";
import "../../src/styles/console.css";
import "./omni.css";

createApp(OmniApp).mount("#app");
