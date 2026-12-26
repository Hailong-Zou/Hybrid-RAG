#pragma once
#include "server-agentic-core.h"
#include <functional>
struct server_models;
agentic_rag::json run_agentic_server(server_models & models, const agentic_rag::json & body,
                                    const std::function<bool()> & should_stop);
