import { BrowserRouter, Route, Routes } from "react-router-dom";
import { MainLayout } from "./components/layout/MainLayout";
import { useBackendStatus } from "./hooks/useBackendStatus";
import { Dashboard } from "./pages/Dashboard";
import { Forecasting } from "./pages/Forecasting";
import { Sensors } from "./pages/Sensors";
import { ModelInformation } from "./pages/ModelInformation";
import { TrafficMonitor } from "./pages/TrafficMonitor";
import { TrafficIntelligence } from "./pages/TrafficIntelligence";

export function App() {
  const status = useBackendStatus();

  return (
    <BrowserRouter>
      <MainLayout connection={status.connection}>
        <Routes>
          <Route path="/" element={<Dashboard status={status} />} />
          <Route path="/monitor" element={<TrafficMonitor />} />
          <Route path="/intelligence" element={<TrafficIntelligence />} />
          <Route path="/forecasting" element={<Forecasting />} />
          <Route path="/sensors" element={<Sensors />} />
          <Route path="/models" element={<ModelInformation />} />
        </Routes>
      </MainLayout>
    </BrowserRouter>
  );
}

export default App;
