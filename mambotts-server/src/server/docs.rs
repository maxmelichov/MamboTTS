use utoipa::OpenApi;
use utoipa_swagger_ui::SwaggerUi;

use super::{
    dto::{
        CancelBody, CancelResponse, DiacritizeBody, DiacritizeResponse, HealthResponse,
        LanguagesResponse, LoadBody, LoadResponse, ModelsResponse, PhonemeInventoryResponse,
        PhonemizeBody, PhonemizeResponse, RenameVoiceBody, SpeechBody, StatusResponse,
        VoicesResponse,
    },
    errors::{ErrorBody, ErrorDetail},
    handlers,
    sources::{HebrewG2pPolicy, HebrewG2pSource, ModelSource, ModelSourceFile, ModelSourcesResponse},
};
use crate::runtime::{Language, VoiceItem};

#[derive(OpenApi)]
#[openapi(
    info(
        title = "MamboTTS API",
        description = "Local BlueV3 text-to-speech HTTP API served by mambotts-server. \
                       Speaks Hebrew, English, Spanish, German, Italian and Russian \
                       (he, en, es, de, it, ru) in the bundle's voices or in voices \
                       cloned from a recording (POST /v1/voices/clone)."
    ),
    paths(
        handlers::state::health,
        handlers::metadata::skill_handler,
        handlers::state::models,
        handlers::metadata::model_sources_handler,
        handlers::metadata::model_file_handler,
        handlers::load::model_load,
        handlers::state::model_unload,
        handlers::state::languages,
        handlers::state::voices,
        handlers::voices::clone_voice,
        handlers::voices::rename_voice,
        handlers::voices::delete_voice,
        handlers::speech::speech,
        handlers::speech::cancel_speech,
        handlers::speech::phonemize,
        handlers::speech::diacritize,
        handlers::speech::phoneme_inventory,
    ),
    components(schemas(
        ErrorBody,
        ErrorDetail,
        HealthResponse,
        ModelsResponse,
        LanguagesResponse,
        VoicesResponse,
        VoiceItem,
        RenameVoiceBody,
        StatusResponse,
        LoadResponse,
        LoadBody,
        SpeechBody,
        CancelBody,
        CancelResponse,
        PhonemizeBody,
        PhonemizeResponse,
        DiacritizeBody,
        DiacritizeResponse,
        PhonemeInventoryResponse,
        Language,
        ModelSourceFile,
        HebrewG2pSource,
        HebrewG2pPolicy,
        ModelSource,
        ModelSourcesResponse,
    ))
)]
struct ApiDoc;

pub fn swagger_ui() -> SwaggerUi {
    SwaggerUi::new("/docs").url("/openapi.json", ApiDoc::openapi())
}
