import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Election Night in America — Live GNN Presidential Simulator",
  description: "538 Electoral Vote interactive Election Night simulation powered by a Neo4j Heterogeneous GNN.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="bg-slate-950 text-slate-100 antialiased min-h-screen">
        {children}
      </body>
    </html>
  );
}