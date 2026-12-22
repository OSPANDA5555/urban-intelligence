import type { ReactNode } from "react";
import type { ConnectionState } from "../../hooks/useBackendStatus";
import { Header } from "./Header";
import { Sidebar } from "./Sidebar";

interface Props {
  connection: ConnectionState;
  children: ReactNode;
}

export function MainLayout({ connection, children }: Props) {
  return (
    <div className="flex min-h-screen flex-col bg-zinc-950 text-zinc-100 md:flex-row">
      <Sidebar />
      <div className="flex min-w-0 flex-1 flex-col">
        <Header connection={connection} />
        <main className="mx-auto w-full max-w-7xl flex-1 p-5 md:p-7">{children}</main>
      </div>
    </div>
  );
}
