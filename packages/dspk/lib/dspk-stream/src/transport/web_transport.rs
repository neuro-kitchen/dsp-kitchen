//! A page's WebTransport session (as lucem's: one stream per request; the first one says who the
//! page is).

use std::sync::Arc;

use prost::Message as _;
use serde::{Deserialize, Serialize};

use super::server::{Current, Opened};
use super::web::{HELLO_TIMEOUT, MAX_WEB_FRAME_BYTES, State, answer_page, same_origin, web_error, welcome};
use crate::error::{StreamError, StreamResult};
use crate::protocol::wire;
use kitchen_network::auth::Peer;
use kitchen_network::pair::WebHello;
use kitchen_network::pairing::{PairReply, PairToken};

/// Largest JSON message while a page says who it is.
const MAX_HELLO_BYTES: usize = 64 << 10;

async fn read_frame(recv: &mut wtransport::RecvStream, max: usize) -> StreamResult<Vec<u8>> {
    let mut len = [0u8; 4];
    recv.read_exact(&mut len).await.map_err(web_error)?;
    let len = u32::from_be_bytes(len) as usize;
    if len > max {
        return Err(StreamError::TooLarge { len, max });
    }
    let mut body = vec![0u8; len];
    recv.read_exact(&mut body).await.map_err(web_error)?;
    Ok(body)
}

async fn write_frame(send: &mut wtransport::SendStream, bytes: &[u8]) -> StreamResult<()> {
    let mut frame = Vec::with_capacity(4 + bytes.len());
    frame.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
    frame.extend_from_slice(bytes);
    send.write_all(&frame).await.map_err(web_error)
}

async fn wt_send_json(send: &mut wtransport::SendStream, message: &impl Serialize) -> StreamResult<()> {
    write_frame(send, serde_json::to_string(message).map_err(web_error)?.as_bytes()).await
}

async fn wt_next_json<M: for<'de> Deserialize<'de>>(recv: &mut wtransport::RecvStream) -> StreamResult<M> {
    serde_json::from_slice(&read_frame(recv, MAX_HELLO_BYTES).await?).map_err(web_error)
}

/// Who the page is, on the session's first stream: by its token, or by pairing now.
async fn identify_wt(
    send: &mut wtransport::SendStream,
    recv: &mut wtransport::RecvStream,
    state: &State,
) -> StreamResult<Option<Peer>> {
    match wt_next_json::<WebHello>(recv).await? {
        // A page holds no certificate; computers come in over QUIC with theirs
        WebHello::Certificate {} | WebHello::PairCertificate { .. } => Ok(None),
        WebHello::Token { token } => Ok(state.authority.authorize_token(&token)),
        WebHello::Pair { pair } => {
            let pairing = match state.authority.pairing_start(&pair) {
                Ok((pairing, reply)) => {
                    wt_send_json(send, &reply).await?;
                    pairing
                }
                Err(refusal) => {
                    wt_send_json(send, &refusal).await?;
                    return Ok(None);
                }
            };
            let proof: PairToken = wt_next_json(recv).await?;
            let reply = state.authority.pairing_finish_token(pairing, &proof, &state.names);
            let peer = match &reply {
                PairReply::Token { token, .. } => state.authority.authorize_token(token),
                _ => None,
            };
            wt_send_json(send, &reply).await?;
            Ok(peer)
        }
    }
}

/// One page's session: who it is, then a stream per request.
pub(super) async fn webtransport_session(
    incoming: wtransport::endpoint::IncomingSession,
    state: Arc<State>,
) -> StreamResult<()> {
    let request = incoming.await.map_err(web_error)?;
    if let Some(runtime) = state.runtime.clone().filter(|r| r.is_session(request.path())) {
        return runtime.session(request).await.map_err(web_error);
    }
    if request.path() != kitchen_network::service().webtransport_path() {
        request.not_found().await;
        return Ok(());
    }
    if !same_origin(request.origin(), request.authority()) {
        tracing::warn!("webtransport: refused a session from {:?} (not the page's origin)", request.origin());
        request.forbidden().await;
        return Ok(());
    }
    let connection = request.accept().await.map_err(web_error)?;
    let (mut send, mut recv) = connection.accept_bi().await.map_err(web_error)?;
    let peer = match tokio::time::timeout(HELLO_TIMEOUT, identify_wt(&mut send, &mut recv, &state)).await {
        Ok(Ok(Some(peer))) => peer,
        Ok(Ok(None)) => {
            connection.close(wtransport::VarInt::from_u32(1), b"not let in");
            return Err(StreamError::protocol("not let in"));
        }
        Ok(Err(e)) => return Err(e),
        Err(_) => return Err(StreamError::protocol("the page did not say who it is")),
    };
    let device = state.device.clone();
    wt_send_json(&mut send, &welcome(&device, &peer)).await?;
    tracing::info!("webtransport: {} connected ({})", peer.name, peer.permission);
    let current: Current = Opened::with(device.recording.clone());
    let peer = Arc::new(peer);
    // One stream per request, answered concurrently; a stream the page closes is a request it no
    // longer wants (the answer's write fails, nothing else waits on it)
    loop {
        let Ok((mut send, mut recv)) = connection.accept_bi().await else { break };
        let (device, current, peer) = (device.clone(), current.clone(), peer.clone());
        tokio::spawn(async move {
            let request = read_frame(&mut recv, MAX_WEB_FRAME_BYTES)
                .await
                .and_then(|b| wire::Request::decode(b.as_slice()).map_err(web_error));
            let response = answer_page(request, &device, &current, &peer).await;
            if write_frame(&mut send, &response.encode_to_vec()).await.is_ok() {
                let _ = send.finish().await;
            }
        });
    }
    Ok(())
}
