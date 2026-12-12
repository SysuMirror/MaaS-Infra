if (typeof localStorage !== "undefined" && localStorage.getItem("sse_infra_theme") === "dark") {
  document.documentElement.setAttribute("data-theme", "dark");
}
import { createApp } from "vue";
import App from "./App.vue";
import "./styles/console.css";

createApp(App).mount("#app");
