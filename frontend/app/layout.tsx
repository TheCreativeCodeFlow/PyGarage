import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "PyGarage // Vision Lab — Computer Vision Workstation",
  description: "Real-time Multi-Face, Multi-Hand, Finger Analysis and Gesture Recognition Laboratory",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="bg-background text-foreground antialiased selection:bg-lab-cyan selection:text-black">
        {children}
      </body>
    </html>
  );
}
