import "./styles/studio.css";
import { mountLiveStudioApp } from "./ui/liveStudioApp";

const appRoot = document.getElementById("app");
if (appRoot) {
  mountLiveStudioApp(appRoot);
}
