import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import "@fontsource/source-sans-3/400.css";
import "@fontsource/source-sans-3/600.css";
import "@fontsource/source-code-pro/400.css";
import "@fontsource/source-code-pro/600.css";
import "./tokens.css";
import "./styles.css";
import Simulator from "./pages/Simulator";
import Policies from "./pages/Policies";
import Venus from "./pages/Venus";
import Results from "./pages/Results";
import Industry from "./pages/Industry";
import { Header } from "./components";

const NAV = [{ to: "/", text: "How policies work" }, { to: "/simulator", text: "Simulator" },
  { to: "/results", text: "Results" }, { to: "/industry", text: "Industry tools" }];

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <Header site="GPU Cluster Scheduling Simulator" links={NAV} />
      <Routes>
        <Route path="/" element={<Policies />} />
        <Route path="/simulator" element={<Venus />} />
        <Route path="/results" element={<Results />} />
        <Route path="/industry" element={<Industry />} />
        <Route path="/sandbox" element={<Simulator />} />
        <Route path="/schedulers" element={<Navigate to="/" replace />} />
        <Route path="/lab" element={<Navigate to="/results" replace />} />
      </Routes>
    </BrowserRouter>
  </StrictMode>,
);
