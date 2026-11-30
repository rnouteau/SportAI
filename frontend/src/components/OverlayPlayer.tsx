import type { Ref } from "react";

type OverlayPlayerProps = {
  url: string;
  ref?: Ref<HTMLVideoElement>; // lets the page move the video (timeline clicks)
  onTimeUpdate?: (time: number) => void; // current position, in seconds
};

export default function OverlayPlayer({ url, ref, onTimeUpdate }: OverlayPlayerProps) {
  return (
    <div className="overflow-hidden rounded-xl bg-black shadow-sm">
      <video
        ref={ref}
        src={url}
        controls
        preload="metadata"
        playsInline
        onTimeUpdate={(e) => onTimeUpdate?.(e.currentTarget.currentTime)}
        className="aspect-video w-full"
      >
        Your browser cannot play this video
      </video>
    </div>
  );
}
