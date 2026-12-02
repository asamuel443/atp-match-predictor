import { Routes, Route, NavLink } from "react-router-dom";
import PredictPage from "./pages/PredictPage";
import clsx from "clsx";

function Nav() {
  const link = ({ isActive }: { isActive: boolean }) =>
    clsx("px-4 py-2 rounded-lg text-sm font-medium transition-all",
      isActive ? "bg-gray-700 text-white" : "text-gray-400 hover:text-white");

  return (
    <nav className="border-b border-gray-800 px-4 py-3 flex items-center gap-2">
      <span className="mr-4 font-bold text-white">🎾 ATP Predictor</span>
      <NavLink to="/" className={link} end>Predict</NavLink>
    </nav>
  );
}

export default function App() {
  return (
    <div className="min-h-screen bg-gray-950">
      <Nav />
      <Routes>
        <Route path="/" element={<PredictPage />} />
      </Routes>
    </div>
  );
}
