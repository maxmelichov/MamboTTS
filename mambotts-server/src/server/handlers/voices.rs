use axum::{
    Json,
    body::Bytes,
    extract::{Path, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};

use super::super::{
    dto::{CloneVoiceQuery, RenameVoiceBody, StatusResponse},
    errors::write_error,
    state::{EngineError, SharedServer},
};
use crate::runtime::VoiceItem;

/// The largest recording `/v1/voices/clone` takes. Only about the first 9 s
/// are read; this leaves room for a long WAV someone did not trim.
pub const MAX_CLONE_BYTES: usize = 64 * 1024 * 1024;

fn failed(err: EngineError) -> Response {
    match err {
        EngineError::NoModel => write_error(StatusCode::SERVICE_UNAVAILABLE, "no_model", "no model loaded"),
        EngineError::Cancelled => write_error(StatusCode::CONFLICT, "cancelled", "cancelled"),
        // A recording that cannot be read, a short clip, a bad name or an
        // unknown voice: the request's fault, said in the error's words.
        EngineError::Failed(err) => write_error(StatusCode::BAD_REQUEST, "invalid_request", format!("{err:#}")),
    }
}

#[utoipa::path(
    post,
    path = "/v1/voices/clone",
    params(CloneVoiceQuery),
    request_body(content = Vec<u8>, content_type = "application/octet-stream",
        description = "The reference recording: WAV, MP3, FLAC, OGG or M4A, any sample rate. 8-10 s of one clean speaker works best; only about the first 9 s are read, and under 1 s is refused."),
    responses(
        (status = 200, body = VoiceItem),
        (status = 400, description = "Unreadable or too short a recording, or a bad name"),
        (status = 503, description = "No model loaded")
    )
)]
pub async fn clone_voice(
    State(server): State<SharedServer>,
    Query(query): Query<CloneVoiceQuery>,
    body: Bytes,
) -> Response {
    if body.is_empty() {
        return write_error(StatusCode::BAD_REQUEST, "invalid_request", "send the recording as the request body");
    }
    let extension = std::path::Path::new(&query.filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    let name = query.name;
    match server
        .with_voices(move |ctx| ctx.clone_voice(&name, body.to_vec(), extension.as_deref()))
        .await
    {
        Ok(item) => Json(item).into_response(),
        Err(err) => failed(err),
    }
}

#[utoipa::path(
    patch,
    path = "/v1/voices/{id}",
    params(("id" = String, Path, description = "A cloned voice's id")),
    request_body = RenameVoiceBody,
    responses((status = 200, body = VoiceItem), (status = 400))
)]
pub async fn rename_voice(
    State(server): State<SharedServer>,
    Path(id): Path<String>,
    Json(body): Json<RenameVoiceBody>,
) -> Response {
    match server.with_voices(move |ctx| ctx.rename_voice(&id, &body.name)).await {
        Ok(item) => Json(item).into_response(),
        Err(err) => failed(err),
    }
}

#[utoipa::path(
    delete,
    path = "/v1/voices/{id}",
    params(("id" = String, Path, description = "A cloned voice's id")),
    responses((status = 200, body = StatusResponse), (status = 400))
)]
pub async fn delete_voice(State(server): State<SharedServer>, Path(id): Path<String>) -> Response {
    match server.with_voices(move |ctx| ctx.delete_voice(&id)).await {
        Ok(()) => Json(StatusResponse {
            status: "deleted".into(),
        })
        .into_response(),
        Err(err) => failed(err),
    }
}
