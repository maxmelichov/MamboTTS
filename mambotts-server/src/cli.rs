use std::path::PathBuf;

use anyhow::Result;
use clap::{ArgAction, Parser, Subcommand};

use crate::{
    parent::watch_parent,
    runtime::RuntimeParams,
    server::{LoadParams, Server, listen_and_serve},
};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const COMMIT: &str = match option_env!("MAMBOTTS_COMMIT") {
    Some(commit) => commit,
    None => "dev",
};

#[derive(Debug, Parser)]
#[command(name = "mambotts-server", version = VERSION, about = "MamboTTS local TTS server")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, short, default_value_t = 0)]
        port: u16,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        renikud: Option<PathBuf>,
        /// A `surface<TAB>IPA` file whose entries always win in Hebrew G2P.
        ///
        /// Every entry is validated against the Hebrew surface when it loads;
        /// one that cannot be read that way is reported and skipped.
        #[arg(long)]
        lexicon: Option<PathBuf>,
        /// Where voices cloned from recordings are kept (also
        /// `MAMBOTTS_VOICES_DIR`); without it they last until the server stops.
        #[arg(long)]
        voices_dir: Option<PathBuf>,
        #[arg(long, default_value_t = true, action = ArgAction::Set)]
        exit_with_parent: bool,
    },
}

pub async fn run() -> Result<()> {
    match Args::parse().command {
        Command::Serve {
            host,
            port,
            model_dir,
            renikud,
            lexicon,
            voices_dir,
            exit_with_parent,
        } => {
            if let Some(dir) = &voices_dir {
                // Loads that name no directory (the desktop's do) use this one.
                crate::runtime::set_default_voices_dir(dir.clone());
            }
            if exit_with_parent {
                tokio::spawn(watch_parent());
            }
            if let Some(lexicon) = lexicon {
                if !lexicon.is_file() {
                    anyhow::bail!("--lexicon {} does not exist", lexicon.display());
                }
                crate::runtime::set_lexicon_path(lexicon);
            }
            let server = Server::new(VERSION.into(), COMMIT.into());
            if model_dir.is_some() || renikud.is_some() {
                let (Some(model_dir), Some(renikud_path)) = (model_dir, renikud) else {
                    anyhow::bail!("--model-dir and --renikud must be provided together");
                };
                server
                    .load_model(LoadParams {
                        runtime: mambotts_registry::DEFAULT_RUNTIME_ID.into(),
                        params: RuntimeParams::Blue {
                            model_dir,
                            renikud_path,
                            speaker: 0,
                            target_speaker: 0,
                            voices_dir: voices_dir
                                .or_else(|| std::env::var_os("MAMBOTTS_VOICES_DIR").map(Into::into)),
                        },
                    })
                    .await?;
            }
            listen_and_serve(&host, port, server).await
        }
    }
}
