if (typeof localStorage !== "undefined" && localStorage.getItem("sse_search_theme") === "dark") {
  document.documentElement.setAttribute("data-theme", "dark");
}
import { createApp } from "vue";
import App from "./App.vue";
import "./style.css";

createApp(App).mount("#app");
