import "@fontsource-variable/atkinson-hyperlegible-next/wght.css";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { serverBackend } from "./server-backend";
import "./style.css";

createRoot(document.getElementById("root")!).render(<App backend={serverBackend} />);
