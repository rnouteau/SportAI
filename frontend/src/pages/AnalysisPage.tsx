import { useQuery } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { Link, useParams } from "react-router";
import { fetchAnalysis, type AnalysisSummary } from "../api/client";
import BounceMap from "../components/BounceMap";
import EventTimeline from "../components/EventTimeline";
import OverlayPlayer from "../components/OverlayPlayer";
import PlayerStatsCard from "../components/PlayerStatsCard";
import StatItem from "../components/StatItem";
import StatusMessage from "../components/StatusMessage";
import { formatDuration, videoTitle } from "../utils/format";

type AnalysisDetailsProps = {
  id: string;
};

/** Number of rallies, longest one and mean number of shots. */
function RallyStats({ rallies }: { rallies: AnalysisSummary["rallies"] }) {
  const shots = rallies.map((r) => r.shots);
  const mean = shots.length ? shots.reduce((a, b) => a + b, 0) / shots.length : null;
  return (
    <dl className="grid grid-cols-3 gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <StatItem label="Rallies" value={String(rallies.length)} size="lg" />
      <StatItem
        label="Longest"
        value={shots.length ? `${Math.max(...shots)} shots` : "-"}
        size="lg"
      />
      <StatItem
        label="Mean"
        value={mean === null ? "-" : `${mean.toFixed(1)} shots`}
        size="lg"
      />
    </dl>
  );
}

function AnalysisDetails({ id }: AnalysisDetailsProps) {
  const { data, isPending, isError, error } = useQuery({
    queryKey: ["analysis", id],
    queryFn: () => fetchAnalysis(id),
  });
  // Hooks before the early returns: React needs the same hooks on every render
  const videoRef = useRef<HTMLVideoElement>(null);
  const [currentTime, setCurrentTime] = useState(0);

  function seek(time: number) {
    if (videoRef.current) {
      videoRef.current.currentTime = time;
    }
    setCurrentTime(time);
  }

  if (isPending) {
    return <StatusMessage>Loading the analysis...</StatusMessage>;
  }

  if (isError) {
    return (
      <StatusMessage tone="error">
        Could not load this analysis: {error.message}
      </StatusMessage>
    );
  }

  return (
    <article className="space-y-10">
      <header>
        <h1
          className="text-2xl font-bold tracking-tight break-words"
          title={data.video_name}
        >
          {videoTitle(data.video_name)}
        </h1>
        <dl className="mt-4 flex flex-wrap gap-x-10 gap-y-4">
          <StatItem label="Duration" value={formatDuration(data.duration_s)} />
          <StatItem label="Frames" value={String(data.frame_count)} />
          <StatItem label="Frame rate" value={`${data.fps.toFixed(0)} fps`} />
          <StatItem label="Players" value={String(data.players.length)} />
        </dl>
      </header>

      <section>
        <h2 className="mb-4 text-lg font-semibold">Overlay video</h2>
        {data.overlay_url ? (
          <OverlayPlayer url={data.overlay_url} ref={videoRef} onTimeUpdate={setCurrentTime} />
        ) : (
          <StatusMessage>No overlay video for this analysis.</StatusMessage>
        )}
        {data.events.length > 0 && (
          <div className="mt-4">
            <EventTimeline
              events={data.events}
              rallies={data.rallies}
              duration={data.duration_s}
              currentTime={currentTime}
              onSeek={seek}
            />
          </div>
        )}
      </section>

      {data.events.length > 0 && (
        <section>
          <h2 className="mb-4 text-lg font-semibold">Rallies and bounces</h2>
          <div className="grid items-start gap-6 md:grid-cols-2">
            <RallyStats rallies={data.rallies} />
            <BounceMap events={data.events} />
          </div>
        </section>
      )}

      <section>
        <h2 className="mb-4 text-lg font-semibold">Players</h2>
        {data.players.length === 0 ? (
          <StatusMessage>No player stats for this analysis.</StatusMessage>
        ) : (
          <ul className="grid gap-6 md:grid-cols-2">
            {data.players.map((player) => (
              <li key={player.id}>
                <PlayerStatsCard player={player} />
              </li>
            ))}
          </ul>
        )}
      </section>
    </article>
  );
}

export default function AnalysisPage() {
  const { id } = useParams();

  return (
    <div>
      <Link
        to="/"
        className="text-sm font-medium text-slate-600 hover:text-blue-700"
      >
        ← All analyses
      </Link>
      <div className="mt-4">
        {id ? (
          <AnalysisDetails id={id} />
        ) : (
          <StatusMessage tone="error">Missing analysis id.</StatusMessage>
        )}
      </div>
    </div>
  );
}
