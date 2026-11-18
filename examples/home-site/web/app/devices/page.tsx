"use client";

import { faCamera, faPlug } from "@fortawesome/free-solid-svg-icons";
import { FontAwesomeIcon } from "@fortawesome/react-fontawesome";
import { useState } from "react";
import { PageTitle, SourceProblem } from "@/components/PageTitle";
import { postJson, timeAgo, useHome } from "@/components/useHome";
import { Card } from "@/ui/Card";
import { Switch } from "@/ui/Switch";

function Status({ ok }: { ok: boolean }) {
	return (
		<span className="flex gap-1.5 items-center text-xs text-gray-10">
			<span className={ok ? "rounded-full size-2 bg-green-500" : "rounded-full size-2 bg-red-500"} />
			{ok ? "Connected" : "Not connected"}
		</span>
	);
}

export default function Devices() {
	const { state, refresh } = useHome();
	const [switching, setSwitching] = useState(false);
	const [switchError, setSwitchError] = useState<string | null>(null);
	const camera = state?.camera ?? null;
	const plug = state?.plug ?? null;

	// The only place the plug changes state: a person's tap here.
	const switchPlug = async (on: boolean) => {
		setSwitching(true);
		setSwitchError(null);
		try {
			await postJson("/api/plug", { on });
			await refresh();
		} catch (failure) {
			setSwitchError(failure instanceof Error ? failure.message : "The plug did not switch.");
		} finally {
			setSwitching(false);
		}
	};

	return (
		<>
			<PageTitle title="Devices" />
			<div className="flex flex-col gap-4 max-w-lg">
				<Card className="flex flex-col gap-4">
					<div className="flex gap-3 items-center">
						<div className="flex justify-center items-center rounded-lg size-9 bg-gray-3">
							<FontAwesomeIcon icon={faCamera} className="text-gray-12 size-[14px]" />
						</div>
						<div className="flex flex-col flex-1 min-w-0">
							<p className="text-sm font-medium text-gray-12">Camera</p>
							<p className="text-xs text-gray-10">
								{camera?.value ? `${camera.value.width} × ${camera.value.height}, RTSP` : "RTSP"}
							</p>
						</div>
						<Status ok={Boolean(camera?.value_time) && !camera?.error} />
					</div>
					<SourceProblem error={camera?.error ?? null} since={camera?.value_time ? timeAgo(camera.value_time) : null} />
				</Card>
				<Card className="flex flex-col gap-4">
					<div className="flex gap-3 items-center">
						<div className="flex justify-center items-center rounded-lg size-9 bg-gray-3">
							<FontAwesomeIcon icon={faPlug} className="text-gray-12 size-[14px]" />
						</div>
						<div className="flex flex-col flex-1 min-w-0">
							<p className="text-sm font-medium truncate text-gray-12">{plug?.value?.name ?? "Plug"}</p>
							<p className="text-xs text-gray-10">{plug?.value ? `${plug.value.model}, local API` : "Local API"}</p>
						</div>
						<Status ok={Boolean(plug?.value_time) && !plug?.error} />
					</div>
					<div className="flex justify-between items-center pt-4 border-t border-gray-3">
						<p className="text-sm text-gray-12">Power</p>
						<Switch
							checked={plug?.value?.on ?? false}
							disabled={!plug?.value || switching}
							onCheckedChange={switchPlug}
						/>
					</div>
					{switchError && <p className="text-sm text-red-500">{switchError}</p>}
					<SourceProblem error={plug?.error ?? null} since={plug?.value_time ? timeAgo(plug.value_time) : null} />
				</Card>
			</div>
		</>
	);
}
